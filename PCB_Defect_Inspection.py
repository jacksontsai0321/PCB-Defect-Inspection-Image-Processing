"""PCB Defect Inspection GUI - four classical image-processing methods.

Run directly: python PCB_Defect_Inspection.py
The default list is loaded from the official DeepPCB test split.
Extra-effort buttons can add multiple images or a whole image folder.
No machine learning is used. Dataset labels are used only for evaluation.
"""
from __future__ import annotations

import base64
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

# PDF reporting is an optional extra-effort feature.
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as PDFImage
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    PDF_REPORT_AVAILABLE=True
except ImportError:
    PDF_REPORT_AVAILABLE=False

DEEPPCB_NAMES = {1: "open", 2: "short", 3: "mouse_bite", 4: "spur", 5: "spurious_copper", 6: "pin_hole"}
YOLO_NAMES = {0: "mouse_bite", 1: "spur", 2: "missing_hole", 3: "short", 4: "open_circuit", 5: "spurious_copper"}


@dataclass
class Box:
    x: int; y: int; w: int; h: int; label: str = "candidate"
    @property
    def area(self): return self.w * self.h


def read(path: Path):
    image = cv2.imread(str(path))
    if image is None: raise FileNotFoundError(f"Cannot load: {path}")
    return image


def labels(path: Path, width: int, height: int):
    """Read DeepPCB x1/y1/x2/y2 labels, with old YOLO labels as fallback."""
    answer = []
    # DeepPCB: group123/123/123000_test.jpg -> group123/123_not/123000.txt
    deep_stem=path.stem.removesuffix("_test")
    label_path=path.parent.parent/f"{path.parent.name}_not"/f"{deep_stem}.txt"
    deep_format=label_path.exists()
    if not deep_format:
        label_path=path.parent.parent/"labels"/f"{path.stem}.txt"
    if not label_path.exists(): return answer
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values)!=5: continue
        if deep_format:
            x1,y1,x2,y2,c=map(int,values)
            x1,y1=max(0,x1),max(0,y1); x2,y2=min(width,x2),min(height,y2)
            answer.append(Box(x1,y1,max(1,x2-x1),max(1,y2-y1),DEEPPCB_NAMES.get(c,str(c))))
        else:
            c,cx,cy,bw,bh=map(float,values)
            w,h=round(bw*width),round(bh*height)
            x,y=max(0,round(cx*width-w/2)),max(0,round(cy*height-h/2))
            answer.append(Box(x,y,min(w,width-x),min(h,height-y),YOLO_NAMES.get(int(c),str(int(c)))))
    return answer


def iou(a, b):
    left, top, right, bottom = max(a.x,b.x), max(a.y,b.y), min(a.x+a.w,b.x+b.w), min(a.y+a.h,b.y+b.h)
    overlap = max(0,right-left) * max(0,bottom-top)
    return overlap / (a.area + b.area - overlap) if a.area + b.area - overlap else 0


def metrics(predicted, truth):
    # IoU measures how much a red candidate box overlaps a green ground-truth box.
    best_iou=max((iou(prediction,actual) for prediction in predicted for actual in truth),default=0.0)
    available, tp = set(range(len(truth))), 0
    for prediction in predicted:
        best = max(available, key=lambda n:iou(prediction,truth[n]), default=None)
        if best is not None and iou(prediction, truth[best]) >= .33: tp, available = tp+1, available-{best}
    fp, fn = len(predicted)-tp, len(available)
    precision = tp/(tp+fp) if tp+fp else 0
    recall = tp/(tp+fn) if tp+fn else 0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
    return tp, fp, fn, precision, recall, f1, best_iou


def draw(image, boxes, colour, tag):
    """Draw readable boxes without placing long prediction labels on top of GT."""
    out=image.copy()
    for b in boxes:
        cv2.rectangle(out,(b.x,b.y),(b.x+b.w,b.y+b.h),colour,2)
        label=f"GT: {b.label}" if tag=="GT" else "P"
        # Ground-truth text is above the box; the short prediction label is below.
        text_y=max(15,b.y-5) if tag=="GT" else min(out.shape[0]-4,b.y+b.h+14)
        (text_w,text_h),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.40,1)
        box_top=max(0,text_y-text_h-3)
        cv2.rectangle(out,(b.x,box_top),(min(out.shape[1]-1,b.x+text_w+4),min(out.shape[0]-1,text_y+2)),(20,20,20),-1)
        cv2.putText(out,label,(b.x+2,text_y),cv2.FONT_HERSHEY_SIMPLEX,.40,colour,1,cv2.LINE_AA)
    return out


def boxes_are_near(a, b, gap):
    """Return True when two fragmented regions overlap or are only a few pixels apart."""
    return not (a.x+a.w+gap<b.x or b.x+b.w+gap<a.x or a.y+a.h+gap<b.y or b.y+b.h+gap<a.y)


def merge_nearby_boxes(boxes, gap):
    """Join edge fragments that belong to one physical PCB defect."""
    boxes=list(boxes); changed=True
    while changed:
        changed=False; merged=[]
        while boxes:
            current=boxes.pop(0); index=0
            while index<len(boxes):
                other=boxes[index]
                if boxes_are_near(current,other,gap):
                    left=min(current.x,other.x); top=min(current.y,other.y)
                    right=max(current.x+current.w,other.x+other.w); bottom=max(current.y+current.h,other.y+other.h)
                    current=Box(left,top,right-left,bottom-top); boxes.pop(index); changed=True; index=0
                else: index+=1
            merged.append(current)
        boxes=merged
    return boxes


def contour_boxes(mask, minimum, padding=8, merge_gap=8):
    """Convert a mask to padded, merged defect boxes and ignore border artefacts."""
    clean=mask.copy(); height,width=clean.shape[:2]
    # Pairwise subtraction can create thin white lines at the image border.
    border=3; clean[:border,:]=0; clean[-border:,:]=0; clean[:,:border]=0; clean[:,-border:]=0
    contours,_=cv2.findContours(clean,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    total=height*width; boxes=[]
    for contour in contours:
        if not minimum<=cv2.contourArea(contour)<=total*.20: continue
        x,y,w,h=cv2.boundingRect(contour)
        # A small context margin makes edge-only detections comparable with
        # DeepPCB's ground-truth boxes, which include the surrounding defect area.
        left=max(0,x-padding); top=max(0,y-padding)
        right=min(width,x+w+padding); bottom=min(height,y+h+padding)
        boxes.append(Box(left,top,right-left,bottom-top))
    return merge_nearby_boxes(boxes,merge_gap)


def align(test, reference):
    test=cv2.resize(test,(reference.shape[1],reference.shape[0]))
    warp=np.eye(2,3,dtype=np.float32)
    try:
        cv2.findTransformECC(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),cv2.cvtColor(test,cv2.COLOR_BGR2GRAY),warp,cv2.MOTION_TRANSLATION,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-6))
        return cv2.warpAffine(test,warp,(reference.shape[1],reference.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    except cv2.error: return test


def odd_kernel(value):
    """OpenCV morphology kernels work best here as odd numbers."""
    value=max(3,int(value))
    return value if value % 2 else value + 1


def canny_pipeline(test, enhanced_gray, reference, low, high, minimum_area):
    """Run the Canny image-processing stages and return display results."""
    # Step 1: Gaussian blur reduces small noise before finding edges.
    blurred=cv2.GaussianBlur(enhanced_gray,(5,5),0)

    # Step 2: Canny measures intensity changes (gradients).
    # The high threshold keeps strong edges. The low threshold keeps weak edges
    # only when they are connected to strong edges, producing cleaner outlines.
    test_edges=cv2.Canny(blurred,low,high,L2gradient=True)

    # Step 3: When a normal PCB is supplied, compare both edge maps.
    # White pixels in the difference map indicate changed PCB structure.
    if reference is not None:
        reference_gray=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
        reference_enhanced=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(reference_gray)
        reference_blurred=cv2.GaussianBlur(reference_enhanced,(5,5),0)
        reference_edges=cv2.Canny(reference_blurred,low,high,L2gradient=True)
        candidates=cv2.absdiff(test_edges,reference_edges)
    else:
        candidates=test_edges.copy()

    # Step 4: Closing connects broken edge pieces.
    cleaned=cv2.morphologyEx(candidates,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))

    # Step 5: Opening removes isolated edge noise.
    cleaned=cv2.morphologyEx(cleaned,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))

    # Step 6: Dilation makes the remaining candidate regions easier to mark.
    cleaned=cv2.dilate(cleaned,np.ones((5,5),np.uint8))

    # Step 7: Contours convert the cleaned regions into defect boxes.
    # Canny returns thin edge fragments, so use more context and merge nearby pieces.
    predictions=contour_boxes(cleaned,minimum_area,padding=10,merge_gap=10)
    return test_edges, cleaned, predictions


class App:
    def __init__(self, root):
        self.root=root; root.title("PCB Defect Inspection - Classical Image Processing"); root.geometry("1350x900"); root.minsize(1050,720)
        self.base=Path(__file__).resolve().parent; self.dataset=self.base/"DeepPCB-master"/"PCBData"
        self.files=self.find_images(); self.selected_paths=[]; self.result_cache={}
        self.test_path=None; self.reference_path=None; self.template=None; self.template_rect=None
        self.low=tk.IntVar(value=50); self.high=tk.IntVar(value=150); self.minimum=tk.IntVar(value=60)
        self.adaptive_block=tk.IntVar(value=31); self.adaptive_c=tk.IntVar(value=5)
        self.morph_kernel=tk.IntVar(value=5); self.match=tk.IntVar(value=25)
        self.status=tk.StringVar(value="Select a dataset image, choose one algorithm, then click Run Selected Algorithm."); self.info=tk.StringVar(value="")
        self.methods=("Adaptive Thresholding","Canny Edge Detection","Morphological Operations","Template Matching")
        self.selected_method=tk.StringVar(value="Canny Edge Detection"); self.views={}; self.results={}; self.tabs={}; self.build()

    def apply_style(self):
        """Give the demo a clean, consistent classroom presentation style."""
        self.root.configure(bg="#F4F7FB")
        style=ttk.Style(self.root); style.theme_use("clam")
        style.configure("Title.TLabel",font=("Segoe UI",18,"bold"),foreground="#0B3A66",background="#F4F7FB")
        style.configure("SubTitle.TLabel",font=("Segoe UI",10),foreground="#476175",background="#F4F7FB")
        style.configure("Card.TLabelframe",background="#FFFFFF",borderwidth=1,relief="solid")
        style.configure("Card.TLabelframe.Label",font=("Segoe UI",10,"bold"),foreground="#0B3A66",background="#FFFFFF")
        style.configure("Accent.TButton",font=("Segoe UI",10,"bold"),foreground="white",background="#0B6E99",padding=(12,8))
        style.map("Accent.TButton",background=[("active","#085B80")])
        style.configure("TNotebook.Tab",font=("Segoe UI",10,"bold"),padding=(15,8))
        style.configure("Treeview",font=("Segoe UI",9),rowheight=27,background="#FFFFFF",fieldbackground="#FFFFFF")
        style.configure("Treeview.Heading",font=("Segoe UI",9,"bold"),foreground="#0B3A66")

    def find_images(self):
        """Load only DeepPCB's official test split and show defective test images."""
        split_file=self.dataset/"test.txt"
        images=[]
        if split_file.exists():
            for line in split_file.read_text(encoding="utf-8").splitlines():
                if not line.strip(): continue
                original=Path(line.split()[0])
                test_name=f"{original.stem}_test{original.suffix}"
                candidate=self.dataset/original.parent/test_name
                if candidate.exists(): images.append(candidate)
        # Fallback keeps the GUI usable if a different DeepPCB copy lacks test.txt.
        if not images and self.dataset.exists(): images=list(self.dataset.rglob("*_test.jpg"))
        return sorted(dict.fromkeys(images))

    def build(self):
        self.apply_style()
        ttk.Label(self.root,text="PCB Defect Inspection System",style="Title.TLabel").pack(anchor="w",padx=16,pady=(14,0))
        ttk.Label(self.root,text="Classical image processing demo - select one technique, inspect its output, then compare results.",style="SubTitle.TLabel").pack(anchor="w",padx=16,pady=(0,10))
        top=ttk.LabelFrame(self.root,text="1. Select an image from your PCB dataset",padding=8,style="Card.TLabelframe"); top.pack(fill="x",padx=12,pady=(0,4))
        self.image_choice=ttk.Combobox(top,state="readonly",width=105,values=[str(p.relative_to(self.base)) for p in self.files])
        self.image_choice.grid(row=0,column=0,columnspan=6,sticky="ew",padx=4); self.image_choice.bind("<<ComboboxSelected>>",self.select_dataset_image)
        ttk.Button(top,text="Add Multiple Images",command=self.add_multiple_images).grid(row=0,column=6,padx=4)
        ttk.Button(top,text="Add Image Folder",command=self.add_image_folder).grid(row=0,column=7,padx=4)
        ttk.Button(top,text="View Selected Images",command=self.open_selected_images,style="Accent.TButton").grid(row=0,column=8,padx=4)
        self.reference_button=ttk.Button(top,text="Choose Reference Manually",command=self.browse_reference)
        self.reference_button.grid(row=1,column=0,padx=4,pady=4,sticky="w")
        self.reference_text=ttk.Label(top,text="Reference: not selected",width=70); self.reference_text.grid(row=1,column=1,columnspan=3,sticky="w")
        self.template_button=ttk.Button(top,text="Full Reference Template: Automatic",command=self.create_template)
        self.template_button.grid(row=1,column=4,padx=4)
        self.template_text=ttk.Label(top,text="Template: waiting for test image",width=32); self.template_text.grid(row=1,column=5,columnspan=2,sticky="w")
        ttk.Label(top,text="Algorithm").grid(row=2,column=8,padx=4,sticky="w")
        self.method_choice=ttk.Combobox(top,textvariable=self.selected_method,state="readonly",values=self.methods,width=28)
        self.method_choice.grid(row=3,column=8,padx=4,sticky="ew"); self.method_choice.bind("<<ComboboxSelected>>",self.update_parameter_controls)
        ttk.Button(top,text="2. Run Selected Algorithm",command=self.run_selected,style="Accent.TButton").grid(row=2,column=9,rowspan=2,padx=10,sticky="nsew")
        self.parameter_frame=ttk.LabelFrame(top,text="Settings for selected technique",padding=6)
        self.parameter_frame.grid(row=2,column=0,rowspan=2,columnspan=8,padx=4,pady=4,sticky="ew")
        self.update_parameter_controls()
        ttk.Button(top,text="Open Full Comparison",command=self.open_full_comparison).grid(row=2,column=10,rowspan=2,padx=(0,8),sticky="nsew")

        self.notebook=ttk.Notebook(self.root); self.notebook.pack(fill="both",expand=True,padx=12,pady=5)
        for name in self.methods:
            page=ttk.Frame(self.notebook,padding=8); self.notebook.add(page,text=name); self.views[name]=[]; self.tabs[name]=page
            for col,title in enumerate(("Input / Intermediate", "Processed Output", "Final Result")):
                frame=ttk.Frame(page,padding=4); frame.grid(row=0,column=col,sticky="nsew"); page.columnconfigure(col,weight=1); page.rowconfigure(0,weight=1)
                ttk.Label(frame,text=title,font=("Segoe UI",10,"bold")).pack(); label=ttk.Label(frame,text="Run algorithm to display result",anchor="center"); label.pack(fill="both",expand=True); self.views[name].append(label)
            ttk.Label(page,text="Red box / P = prediction | Green box / GT = dataset ground truth",foreground="#154f88").grid(row=1,column=0,columnspan=3,pady=5)
        bottom=ttk.LabelFrame(self.root,text="3. Comparison table and saved report images",padding=8,style="Card.TLabelframe"); bottom.pack(fill="x",padx=12,pady=(4,12))
        ttk.Label(bottom,textvariable=self.status,foreground="#154f88").pack(anchor="w"); ttk.Label(bottom,textvariable=self.info,justify="left").pack(anchor="w",pady=3)
        columns=("Algorithm","Candidates","TP","FP","FN","Precision","Recall","F1-score","Best IoU","Time (ms)")
        self.comparison=ttk.Treeview(bottom,columns=columns,show="headings",height=4)
        for column in columns: self.comparison.heading(column,text=column); self.comparison.column(column,width=110,anchor="center")
        self.comparison.pack(fill="x",pady=(5,0))
        ttk.Button(bottom,text="Clear Comparison",command=self.clear_comparison).pack(anchor="e",pady=(5,0))

    def add_parameter(self, column, name, variable, start, end):
        """Add one labelled slider to the changing settings panel."""
        ttk.Label(self.parameter_frame,text=name).grid(row=0,column=column*2,padx=6,sticky="w")
        ttk.Scale(self.parameter_frame,from_=start,to=end,variable=variable,length=135,orient="horizontal").grid(row=1,column=column*2,padx=6)
        ttk.Label(self.parameter_frame,textvariable=variable,width=7).grid(row=1,column=column*2+1,sticky="w")

    def update_parameter_controls(self, event=None):
        """Only show settings that belong to the selected technique."""
        for widget in self.parameter_frame.winfo_children(): widget.destroy()
        method=self.selected_method.get()
        if method=="Adaptive Thresholding":
            self.reference_button.state(["disabled"]); self.template_button.state(["disabled"])
            self.reference_text.config(text="DeepPCB reference is used automatically after local thresholding")
            self.add_parameter(0,"Local block size",self.adaptive_block,3,61)
            self.add_parameter(1,"Threshold constant C",self.adaptive_c,0,20)
            self.add_parameter(2,"Minimum region area",self.minimum,10,500)
        elif method=="Canny Edge Detection":
            self.reference_button.state(["!disabled"]); self.template_button.state(["disabled"])
            self.reference_text.config(text="DeepPCB reference is matched automatically for edge comparison")
            self.add_parameter(0,"Low edge threshold",self.low,0,200)
            self.add_parameter(1,"High edge threshold",self.high,1,255)
            self.add_parameter(2,"Minimum region area",self.minimum,10,500)
        elif method=="Morphological Operations":
            self.reference_button.state(["disabled"]); self.template_button.state(["disabled"])
            self.reference_text.config(text="DeepPCB reference is used automatically before morphology")
            self.add_parameter(0,"Morphology kernel size",self.morph_kernel,3,15)
            self.add_parameter(1,"Minimum region area",self.minimum,10,500)
        else:
            self.reference_button.state(["!disabled"]); self.template_button.state(["disabled"])
            self.reference_text.config(text="The complete DeepPCB _temp image is the defect-free template")
            self.add_parameter(0,"Difference threshold",self.match,5,100)
            self.add_parameter(1,"Minimum region area",self.minimum,10,500)

    def add_to_selected_queue(self, paths):
        """Keep a visible queue of every image chosen for the bulk demo."""
        for path in paths:
            path=Path(path)
            if path not in self.selected_paths: self.selected_paths.append(path)

    def try_auto_reference(self):
        """Match a DeepPCB _test image to its _temp defect-free image."""
        if self.test_path is None: return False
        candidates=[]
        if self.test_path.stem.endswith("_test"):
            candidates.append(self.test_path.with_name(f"{self.test_path.stem.removesuffix('_test')}_temp{self.test_path.suffix}"))
        folders=(self.base/"defect-free-references",self.dataset/"reference",self.dataset/"references")
        possible_names=(self.test_path.name,f"{self.test_path.stem}_normal{self.test_path.suffix}")
        for folder in folders:
            for name in possible_names:
                candidates.append(folder/name)
        for candidate in candidates:
            if candidate.exists():
                self.reference_path=candidate; self.template=None; self.template_rect=None
                self.reference_text.config(text=f"Reference matched automatically: {candidate.name}"); self.template_text.config(text="Template: complete _temp image")
                return True
        self.reference_path=None; self.template=None; self.template_rect=None
        self.reference_text.config(text="No paired _temp reference found - check the DeepPCB folder"); self.template_text.config(text="Template: unavailable")
        return False

    def select_dataset_image(self,event=None):
        self.test_path=self.files[self.image_choice.current()]; self.add_to_selected_queue([self.test_path])
        matched=self.try_auto_reference(); reference_note="Reference matched" if matched else "No paired normal reference found"
        self.status.set(f"Selected: {self.test_path.name} | Queue: {len(self.selected_paths)} image(s) | {reference_note}")

    def refresh_image_list(self):
        """Refresh the image dropdown after a bulk upload."""
        self.files=list(dict.fromkeys(self.files))
        self.image_choice["values"]=[str(path) for path in self.files]

    def add_multiple_images(self):
        """Extra effort: add several PCB images to the dropdown at once."""
        selected=filedialog.askopenfilenames(filetypes=[("Image", "*.jpg *.jpeg *.png *.bmp")])
        if selected:
            paths=[Path(path) for path in selected]; self.files.extend(paths); self.add_to_selected_queue(paths); self.refresh_image_list()
            if self.test_path is None: self.test_path=paths[0]
            self.status.set(f"Added {len(paths)} images. Use 'View Selected Images' to inspect the queue.")

    def add_image_folder(self):
        """Extra effort: add every supported image from one folder."""
        selected=filedialog.askdirectory(title="Choose a folder containing PCB images")
        if selected:
            folder=Path(selected); added=[path for path in folder.iterdir() if path.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}]
            added=sorted(added); self.files.extend(added); self.add_to_selected_queue(added); self.refresh_image_list()
            if added and self.test_path is None: self.test_path=added[0]
            self.status.set(f"Added {len(added)} images from {folder.name}. Use 'View Selected Images' to inspect them.")
    def browse_reference(self):
        value=filedialog.askopenfilename(filetypes=[("Image", "*.jpg *.jpeg *.png *.bmp")])
        if value:
            self.reference_path=Path(value); self.template=None; self.template_rect=None
            self.reference_text.config(text=f"Reference selected: {self.reference_path.name}"); self.template_text.config(text="Template: none")

    def create_template(self):
        if not self.reference_path: messagebox.showwarning("Reference required","First choose the same PCB in its normal, defect-free condition."); return
        image=read(self.reference_path); x,y,w,h=cv2.selectROI("Select one normal component / PCB feature, then press ENTER",image,False,False); cv2.destroyWindow("Select one normal component / PCB feature, then press ENTER")
        if w and h:
            self.template=image[y:y+h,x:x+w].copy(); self.template_rect=(x,y,w,h)
            self.template_text.config(text=f"Template selected: {w} x {h} px")

    def photo(self,image,max_width=410,max_height=470):
        if image.ndim==2: image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        scale=min(max_width/image.shape[1],max_height/image.shape[0],1); image=cv2.resize(image,(round(image.shape[1]*scale),round(image.shape[0]*scale)))
        # OpenCV's PNG encoder expects BGR input and writes correct display colours.
        ok,data=cv2.imencode(".png",image);
        if not ok: raise RuntimeError("Cannot display image")
        return tk.PhotoImage(data=base64.b64encode(data).decode())
    def display(self,method,images):
        for widget,image in zip(self.views[method],images):
            p=self.photo(image); widget.config(image=p,text=""); widget.image=p
    def finish(self,method,original,truth,intermediate,processed,predictions,start):
        # Keep the true DeepPCB black-and-white appearance in every display panel.
        display_intermediate=intermediate.copy(); display_processed=processed.copy(); overlay_base=original.copy()
        overlay=draw(overlay_base,truth,(0,200,0),"GT") if truth else overlay_base
        overlay=draw(overlay,predictions,(0,0,255),"P")
        self.display(method,(display_intermediate,display_processed,overlay)); tp,fp,fn,pr,re,f1,best_iou=metrics(predictions,truth); elapsed=(time.perf_counter()-start)*1000
        # Save display images in memory so the scrollable bulk viewer is readable.
        self.result_cache[(str(self.test_path),method)]=(display_intermediate.copy(),display_processed.copy(),overlay.copy())
        folder=self.base/"results"/self.test_path.stem/method.replace(" ","_"); folder.mkdir(parents=True,exist_ok=True)
        saved=(("01_input.png",original),("02_processed.png",processed),("03_final_overlay.png",overlay))
        for name,img in saved: cv2.imwrite(str(folder/name),img)
        text=f"{method}: candidates={len(predictions)}, TP={tp}, FP={fp}, FN={fn}, Precision={pr:.3f}, Recall={re:.3f}, F1={f1:.3f}, Best IoU={best_iou:.3f}, Time={elapsed:.2f} ms"
        (folder/"metrics.txt").write_text(text,encoding="utf-8"); return text

    def update_comparison(self):
        for item in self.comparison.get_children(): self.comparison.delete(item)
        for method in self.methods:
            if method not in self.results: continue
            values=self.results[method]
            self.comparison.insert("", "end", values=values)

    def clear_comparison(self):
        """Start a fresh comparison before testing a new PCB image."""
        self.results.clear(); self.update_comparison(); self.info.set("Comparison table cleared.")

    def use_queued_image(self, path):
        """Set one image from the scrollable queue as the current test image."""
        self.test_path=Path(path); matched=self.try_auto_reference(); reference_note="Reference matched" if matched else "No paired normal reference found"
        self.status.set(f"Current test image: {self.test_path.name} | {reference_note}")
        if self.test_path in self.files: self.image_choice.current(self.files.index(self.test_path))

    def open_selected_images(self):
        """Show selected inputs and saved outputs in a vertically scrollable window."""
        if not self.selected_paths:
            messagebox.showwarning("No selected images","Select a test image or add multiple images first."); return
        method=self.selected_method.get(); window=tk.Toplevel(self.root); window.title(f"Selected Images - {method}"); window.geometry("1180x760")
        ttk.Label(window,text=f"Selected Images and Results - {method}",style="Title.TLabel").pack(anchor="w",padx=14,pady=(12,6))
        ttk.Label(window,text="Use the mouse wheel or scrollbar. 'Not processed' means that image has not been run with this technique yet.",foreground="#154f88").pack(anchor="w",padx=14,pady=(0,8))
        holder=ttk.Frame(window); holder.pack(fill="both",expand=True,padx=12,pady=(0,12))
        canvas=tk.Canvas(holder,background="#F4F7FB",highlightthickness=0); scrollbar=ttk.Scrollbar(holder,orient="vertical",command=canvas.yview)
        content=ttk.Frame(canvas); canvas.create_window((0,0),window=content,anchor="nw"); canvas.configure(yscrollcommand=scrollbar.set)
        content.bind("<Configure>",lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.pack(side="left",fill="both",expand=True); scrollbar.pack(side="right",fill="y")
        window.preview_images=[]

        for row_number,path in enumerate(self.selected_paths):
            row=ttk.LabelFrame(content,text=f"{row_number+1}. {path.name}",padding=8,style="Card.TLabelframe"); row.grid(row=row_number,column=0,padx=8,pady=6,sticky="ew")
            try: input_image=read(path)
            except Exception as error: ttk.Label(row,text=str(error)).grid(row=0,column=0); continue
            cached=self.result_cache.get((str(path),method))
            shown=(input_image,cached[1],cached[2]) if cached else (input_image,None,None)
            for column,(title,image) in enumerate(zip(("Input","Processed Output","Final Result"),shown)):
                box=ttk.Frame(row,padding=4); box.grid(row=0,column=column,sticky="n")
                ttk.Label(box,text=title,font=("Segoe UI",10,"bold")).pack()
                if image is None: ttk.Label(box,text="Not processed",width=28,anchor="center").pack(pady=60)
                else:
                    preview=self.photo(image,300,180); window.preview_images.append(preview); ttk.Label(box,image=preview).pack(pady=4)
            ttk.Button(row,text="Use This Image",command=lambda selected=path:self.use_queued_image(selected)).grid(row=0,column=3,padx=10,sticky="ns")
        window.bind("<MouseWheel>",lambda event: canvas.yview_scroll(int(-event.delta/120),"units"))

    def open_full_comparison(self):
        """Open a larger table so all four techniques can be compared clearly."""
        window=tk.Toplevel(self.root); window.title("Full Image-Processing Comparison"); window.geometry("1250x360")
        ttk.Label(window,text="Comparison for the currently selected PCB image",style="Title.TLabel").pack(anchor="w",padx=14,pady=(14,8))
        columns=("Algorithm","Candidates","TP","FP","FN","Precision","Recall","F1-score","Best IoU","Time (ms)")
        table=ttk.Treeview(window,columns=columns,show="headings",height=6)
        for column in columns: table.heading(column,text=column); table.column(column,width=115,anchor="center")
        for method in self.methods:
            if method in self.results: table.insert("","end",values=self.results[method])
        table.pack(fill="both",expand=True,padx=14,pady=5)
        explanation=("TP = correct candidate, FP = false alarm, FN = missed defect.  "
                     "Following DeepPCB, a candidate is correct when IoU is at least 0.33. If TP is 0, inspect Best IoU and the red/green boxes.")
        ttk.Label(window,text=explanation,foreground="#154f88").pack(anchor="w",padx=14,pady=(3,12))
        ttk.Button(window,text="Export PDF Report",command=self.export_pdf_report,style="Accent.TButton").pack(anchor="e",padx=14,pady=(0,12))

    def export_pdf_report(self):
        """Extra effort: export the comparison and final images as a PDF."""
        if not self.results or not self.test_path:
            messagebox.showwarning("No results","Run at least one technique before exporting the report."); return
        if not PDF_REPORT_AVAILABLE:
            messagebox.showwarning("PDF package required","Install it once using: pip install reportlab"); return
        default_folder=self.base/"results"/self.test_path.stem; default_folder.mkdir(parents=True,exist_ok=True)
        filename=filedialog.asksaveasfilename(initialdir=default_folder,initialfile="PCB_Inspection_Report.pdf",defaultextension=".pdf",filetypes=[("PDF report","*.pdf")])
        if not filename: return

        # Create a report-ready title and metric table.
        styles=getSampleStyleSheet(); story=[Paragraph("PCB Defect Inspection Report",styles["Title"]),Spacer(1,.3*cm),Paragraph(f"Test image: {self.test_path.name}",styles["Normal"]),Spacer(1,.4*cm)]
        headings=["Technique","Candidates","TP","FP","FN","Precision","Recall","F1","Best IoU","Time (ms)"]
        table_data=[headings]+[self.results[method] for method in self.methods if method in self.results]
        table=Table(table_data,repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#0B6E99")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.5,colors.grey),("FONTSIZE",(0,0),(-1,-1),7),("ALIGN",(1,1),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
        story.extend([table,Spacer(1,.5*cm)])

        # Add the final marked image produced by every completed technique.
        for method in self.methods:
            if method not in self.results: continue
            overlay=self.base/"results"/self.test_path.stem/method.replace(" ","_")/"03_final_overlay.png"
            if overlay.exists():
                report_image=PDFImage(str(overlay)); report_image._restrictSize(12*cm,8*cm)
                story.extend([Paragraph(method,styles["Heading2"]),report_image,Spacer(1,.3*cm)])
        SimpleDocTemplate(filename,pagesize=landscape(A4),rightMargin=1.2*cm,leftMargin=1.2*cm,topMargin=1.2*cm,bottomMargin=1.2*cm).build(story)
        messagebox.showinfo("PDF report created",f"Saved report:\n{filename}")

    def run_selected(self):
        if not self.test_path: messagebox.showwarning("Image required","Select an image from the dataset list first."); return
        method=self.selected_method.get()
        if method=="Canny Edge Detection" and self.low.get()>=self.high.get():
            messagebox.showwarning("Invalid thresholds","Canny high must be higher than Canny low."); return
        if method=="Template Matching" and self.reference_path is None:
            messagebox.showwarning("Reference required","Template Matching needs the same PCB in its normal, defect-free condition."); return
        try:
            # Load the selected PCB image and its automatically paired normal template.
            test=read(self.test_path); reference=read(self.reference_path) if self.reference_path else None
            # DeepPCB pairs are already aligned. Only resize if a manually supplied image differs.
            if reference is not None and test.shape[:2]!=reference.shape[:2]: test=cv2.resize(test,(reference.shape[1],reference.shape[0]))
            # Prepare the image before applying the chosen technique.
            gray=cv2.cvtColor(test,cv2.COLOR_BGR2GRAY); clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(gray); truth=labels(self.test_path,test.shape[1],test.shape[0]); reports=[]
            reference_clahe=None
            if reference is not None:
                reference_gray=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
                reference_clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(reference_gray)
            started=time.perf_counter()
            if method=="Adaptive Thresholding":
                # Step 1: Use an odd block size to examine a small local area.
                # Each area gets its own threshold, which helps with uneven lighting.
                block_size=odd_kernel(self.adaptive_block.get())

                # Step 2: Convert the enhanced grayscale image into black and white.
                # The constant C adjusts how much detail becomes foreground.
                adaptive=cv2.adaptiveThreshold(clahe,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block_size,self.adaptive_c.get())
                if reference_clahe is not None:
                    reference_adaptive=cv2.adaptiveThreshold(reference_clahe,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block_size,self.adaptive_c.get())
                    adaptive_difference=cv2.absdiff(adaptive,reference_adaptive)
                else: adaptive_difference=adaptive

                # Step 3: Opening removes small white noise from the binary image.
                processed=cv2.morphologyEx(adaptive_difference,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
                processed=cv2.morphologyEx(processed,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))

                # Step 4: Contours turn the remaining regions into candidate boxes.
                report=self.finish(method,test,truth,clahe,processed,contour_boxes(processed,self.minimum.get(),padding=5,merge_gap=6),started)
            elif method=="Canny Edge Detection":
                # Run the commented Canny stages above, then display their output.
                edges,processed,predictions=canny_pipeline(test,clahe,reference,self.low.get(),self.high.get(),self.minimum.get())
                report=self.finish(method,test,truth,edges,processed,predictions,started)
            elif method=="Morphological Operations":
                # Step 1: Otsu thresholding creates the binary input needed by morphology.
                kernel_size=odd_kernel(self.morph_kernel.get())
                difference=cv2.absdiff(clahe,reference_clahe) if reference_clahe is not None else clahe
                binary=cv2.threshold(difference,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]

                # Step 2: Opening removes small isolated noise.
                processed=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))

                # Step 3: Closing reconnects broken or separated PCB regions.
                processed=cv2.morphologyEx(processed,cv2.MORPH_CLOSE,np.ones((kernel_size,kernel_size),np.uint8))

                # Step 4: Contours mark the cleaned regions as defect candidates.
                report=self.finish(method,test,truth,binary,processed,contour_boxes(processed,self.minimum.get(),padding=10,merge_gap=8),started)
            else:
                # Step 1: The complete paired _temp image is the defect-free template.
                # Compare it pixel-by-pixel with the already aligned _test image.
                difference=cv2.absdiff(clahe,reference_clahe)

                # Step 2: Keep differences stronger than the selected threshold.
                processed=cv2.threshold(difference,self.match.get(),255,cv2.THRESH_BINARY)[1]

                # Step 3: Remove isolated noise and join nearby changed pixels.
                processed=cv2.morphologyEx(processed,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
                processed=cv2.morphologyEx(processed,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
                processed=cv2.dilate(processed,np.ones((3,3),np.uint8))

                # Step 4: Contours localise mismatches as defect candidates.
                predictions=contour_boxes(processed,self.minimum.get(),padding=10,merge_gap=8)
                report=self.finish(method,test,truth,difference,processed,predictions,started)
            numbers=report.replace(": candidates=", "|").replace(", TP=", "|").replace(", FP=", "|").replace(", FN=", "|").replace(", Precision=", "|").replace(", Recall=", "|").replace(", F1=", "|").replace(", Best IoU=", "|").replace(", Time=", "|").replace(" ms", "").split("|")
            self.results[method]=numbers; self.update_comparison(); self.notebook.select(self.tabs[method])
            if numbers[2]=="0" and int(numbers[1])>0:
                report += " | No TP: red candidates did not overlap a green label by IoU >= 0.33."
            self.info.set(report); self.status.set(f"Completed {method}. Run another selected method to compare it in the table.")
        except Exception as error: messagebox.showerror("Processing error",str(error)); self.status.set("Processing failed. Check image and OpenCV installation.")


if __name__=="__main__":
    root=tk.Tk(); ttk.Style().theme_use("clam"); App(root); root.mainloop()
