"""Standalone Windows GUI. One inference worker, no camera or network."""
import os,sys,queue,time,threading
import tkinter as tk
from tkinter import filedialog,messagebox
from io import BytesIO
from pathlib import Path
from PIL import Image,ImageTk
import engine as gl
from datetime import datetime

BG='#0c1117';PANEL='#151d27';LINE='#28323d';INK='#f2f6fb';MUTED='#a1b2c3';GREEN='#74efc0';DARK='#09291f'
F='Microsoft YaHei UI'
HINTS={'yolo':'21 点 · 单阶段','gesture':'21 点 + 手势标签','landmark':'21 点 + 局部三维','rtm':'21 点 · 双阶段检测','whole':'133 点 · 全身','depth':'133 点 · 相对深度','hagrid':'整图分类 · 无骨架','sapiens':'308 点 · 离线慢速'}
ZH={'Victory':'胜利','Pointing_Up':'向上指','Thumb_Up':'点赞','Thumb_Down':'倒赞','Open_Palm':'张开手掌','Closed_Fist':'握拳','ILoveYou':'我爱你','None':'未分类'}
class App:
    def __init__(self,root):
        self.root=root; root.title('GestureLab  /  手势实验室');root.geometry('1110x775');root.minsize(960,710);root.configure(bg=BG)
        self.job=0;self.results=queue.Queue();self.busy=False;self.data=None;self.img=None
        self.engine='gesture';self.path=gl.BASE/'assets/victory.jpg'
        self.left=tk.Frame(root,bg=PANEL,width=264);self.left.pack(side='left',fill='y');self.left.pack_propagate(False)
        def label(parent,s,sz,color=INK,bold=False,**kw):
            return tk.Label(parent,text=s,font=(F,sz,'bold' if bold else 'normal'),fg=color,bg=parent.cget('bg'),anchor='w',**kw)
        def button(parent,s,fn,pad=5,color=INK,bg=LINE):
            return tk.Button(parent,text=s,command=fn,font=(F,10,'bold'),bg=bg,fg=color,relief='flat',bd=0,padx=12,pady=pad,activebackground=GREEN,activeforeground=DARK,cursor='hand2')
        label(self.left,'GestureLab',22,GREEN,True).pack(fill='x',padx=20,pady=(18,0))
        label(self.left,'本机推理    /    CPU',10,MUTED).pack(fill='x',padx=20,pady=(0,18))
        label(self.left,'选择模型',10,MUTED).pack(fill='x',padx=20,pady=(0,4))
        self.variants={}
        for key,name in gl.NAMES.items():
            btn=button(self.left,name+'\n'+HINTS[key],lambda k=key:self.select(k),2)
            btn.configure(anchor='w',justify='left',font=(F,9))
            btn.pack(fill='x',padx=15,pady=3)
            self.variants[key]=btn
        label(self.left,'图片不上传  ·  不调用摄像头',9,MUTED).pack(side='bottom',fill='x',padx=20,pady=12)
        button(self.left,'打开结果目录  ↗',lambda:os.startfile(gl.OUT),6).pack(side='bottom',padx=15,fill='x')
        main=tk.Frame(root,bg=BG);main.pack(side='left',fill='both',expand=True,padx=22,pady=18)
        head=tk.Frame(main,bg=BG);head.pack(fill='x')
        label(head,'手势与骨架识别',17,INK,True).pack(side='left')
        button(head,'打开本地图片',self.pick,7,DARK,GREEN).pack(side='right')
        controls=tk.Frame(main,bg=BG);controls.pack(fill='x',pady=(16,12))
        label(controls,'样例',10,MUTED).pack(side='left',padx=(0,7))
        self.samples={}
        for name,text in gl.SAMPLES.items():
            btn=button(controls,text,lambda n=name:self.load(gl.BASE/'assets'/(n+'.jpg')))
            btn.pack(side='left',padx=(0,6));self.samples[name]=btn
        self.raw=tk.BooleanVar(value=False)
        tk.Checkbutton(controls,text='对照原图',variable=self.raw,font=(F,10),bg=BG,fg=INK,selectcolor=LINE,activebackground=BG,activeforeground=GREEN,command=self.draw).pack(side='right')
        foot=tk.Frame(main,bg=PANEL);foot.pack(side='bottom',fill='x',pady=(12,0))
        self.desc=label(foot,'',10,MUTED)
        self.desc.pack(side='bottom',fill='x',padx=14,pady=(3,12))
        self.export=button(foot,'导出 PNG + JSON',self.save,6,GREEN)
        self.export.pack(side='right',padx=14,pady=(12,4))
        self.status=label(foot,'',13,INK,True)
        self.status.pack(side='left',fill='x',padx=14,pady=(12,4))
        self.canvas=tk.Canvas(main,bg='#111820',bd=0,highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.draw())
        self.select('gesture');self.poll()
    def pick(self):
        p=filedialog.askopenfilename(title='选择图片',filetypes=[('图片','*.jpg *.jpeg *.bmp *.png *.webp')])
        if p:self.load(Path(p))
    def select(self,key):
        self.engine=key
        for k,b in self.variants.items():b.configure(bg=GREEN if key==k else LINE,fg=DARK if key==k else INK)
        if self.path.parent==gl.BASE/'assets':
            if key in ('whole','depth','sapiens'):self.path=gl.BASE/'assets/pose.jpg'
            elif self.path.stem=='pose':self.path=gl.BASE/'assets/victory.jpg'
        self.load(self.path)
    def load(self,path):
        self.path=path;self.img=None;self.data=None
        self.job+=1;self.raw.set(False)
        for n,b in self.samples.items():b.configure(fg=GREEN if self.path==gl.BASE/'assets'/(n+'.jpg') else INK)
        self.status.configure(text='正在加载模型并识别…');self.desc.configure(text=self.path.name)
        self.export.configure(state='disabled')
        self.canvas.delete('all')
        if not self.busy:self.start()
    def start(self):
        self.busy=True
        def worker(job,key,path):
            try:
                frame=gl.read_image(path);data=gl.run(frame,key)
                self.results.put((job,frame,data,gl.annotate(frame,data),None))
            except Exception as e:self.results.put((job,None,None,None,str(e)))
        threading.Thread(target=worker,args=(self.job,self.engine,self.path),daemon=True).start()
    def draw(self):
        if self.img is None:return
        img=Image.fromarray(gl.cv2.cvtColor(self.frame if self.raw.get() else self.img,gl.cv2.COLOR_BGR2RGB))
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        factor=min((w-8)/img.width,(h-8)/img.height,2.5)
        if factor<=0:return
        self.photo=ImageTk.PhotoImage(img.resize((int(max(1,img.width*factor)),int(max(1,img.height*factor))),Image.Resampling.LANCZOS))
        self.canvas.delete('all');self.canvas.create_image(w//2,h//2,image=self.photo)
    def poll(self):
        try:
            job,self.frame,self.data,self.img,err=self.results.get_nowait()
            self.busy=False
            if job!=self.job:
                self.img=None;self.data=None;self.start()
            elif err:
                self.status.configure(text='无法识别，请换图或检查模型')
                self.desc.configure(text=err[:90])
                if '--check' in sys.argv:print(err,flush=True);self.root.destroy();return
            else:
                self.draw();self.export.configure(state='normal')
                d=self.data;r=d['targets']
                title='未检出目标'
                if r:
                    count=sum(len(row['xy_px']) for row in r)
                    title=f'{len(r)} 个目标  ·  {count} 个关键点'
                    if 'gesture' in r[0]:
                        title='    '.join(f"{ZH.get(x['gesture'],x['gesture'])}  {x['gesture_score']:.1%}" for x in r[:2])
                        if count:title+=f'    /    {count} 点'
                self.status.configure(text=title)
                w,h=d['image_px']
                detail='坐标：像素' if self.engine!='hagrid' else '整图候选，非检测结果'
                if self.engine=='depth':detail='模型相对深度，不是实际距离'
                if self.engine=='rtm':detail='均分不足 0.20 的候选手已过滤'
                self.desc.configure(text=f"{self.path.name[:32]}   ·   {w} × {h} px    /    {d['elapsed_ms']:.1f} ms    /    {detail}")
                if '--check' in sys.argv:
                    print('GUI_OK',title,self.canvas.winfo_width(),self.canvas.winfo_height(),flush=True)
                    self.root.after(350,self.root.destroy);return
        except queue.Empty:pass
        self.root.after(50,self.poll)
    def save(self):
        if self.data is None:return
        target=gl.OUT/('export_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+self.engine)
        try:
            gl.save(target,self.frame,self.data)
            self.desc.configure(text='已保存至 results / '+target.name+'  (.png / .json)')
        except Exception as e:messagebox.showerror('导出失败',str(e))
if __name__=='__main__':
    gl.OUT.mkdir(exist_ok=True)
    root=tk.Tk();app=App(root);root.mainloop()
