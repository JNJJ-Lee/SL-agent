"""Native two-layer grouping UI. Scientific images are displayed only to user."""
from pathlib import Path
from copy import deepcopy
import argparse
import hashlib
import json
import os
import sys
import uuid
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from scripts.grouping_annotation_20261101 import ReviewStore, assign_image, remove_image, add_system, mark_atoms, mark_images
from scripts.backend_foundation_contracts_20261101 import validate_bound_reference
from scripts.grouping_cohort_20261101 import active_inventory,bound_template,next_pending

OUT=ROOT/'outputs/grouping_annotation_20261101'
FOUNDATION=ROOT/'outputs/backend_foundation_20261101'


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_case(row):
    from expert_agent.vision.structure_support import mask_sha
    opath=ROOT/row['observation_path'];apath=ROOT/row['arrays_path']
    if sha(opath)!=row['observation_sha256'] or sha(apath)!=row['arrays_sha256']:
        raise ValueError('当前观测来源发生变化；不能继续把旧编号贴到新图上。')
    template=bound_template(row);obs=read(opath)
    if template['case_id']!=row['case_id'] or template['binding']['observation_sha256']!=row['observation_sha256'] or template['binding']['boundary_digest']!=row['boundary_digest']:
        raise ValueError('模板版本不匹配。')
    if obs['supplementary_diagnostics']['structure_expression']['measurement_version_digest']!=row['boundary_digest']:
        raise ValueError('观测表达与模板版本不匹配。')
    with np.load(apath,allow_pickle=False) as z:
        data={k:z[k].copy() for k in ('data','residual','rms','structure_signal_labels','structure_pixel_mask')}
    parts=obs['supplementary_diagnostics']['structure_expression']['parts']
    masks={p['id']:data['structure_signal_labels']==p['label'] for p in parts}
    union=np.zeros_like(data['structure_pixel_mask'],dtype=bool)
    for atom in template['binding']['atoms']:
        mask=masks[atom['id']]
        if int(mask.sum())!=atom['pixels'] or mask_sha(mask)!=atom['footprint_sha256'] or np.any(mask&union):
            raise ValueError('分区像素与标注模板不对应。')
        union|=mask
    if not np.array_equal(union,data['structure_pixel_mask'].astype(bool)):raise ValueError('分块没有完整覆盖当前选区。')
    data.update(masks=masks,center=obs['nucleus_xy'])
    return template,data


def gui(selfcheck=False):
    if selfcheck:os.environ['QT_QPA_PLATFORM']='offscreen'
    from qtpy import QtCore,QtGui,QtWidgets
    from matplotlib.figure import Figure
    from matplotlib.collections import LineCollection
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
    from structure_review15_display import mask_edges,defaults,normalized,colormaps
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    font_file=Path('C:/Windows/Fonts/msyh.ttc')
    font_family='Microsoft YaHei'
    if font_file.is_file():
        font_id=QtGui.QFontDatabase.addApplicationFont(str(font_file))
        families=QtGui.QFontDatabase.applicationFontFamilies(font_id)
        if families:font_family=families[0]
    app.setFont(QtGui.QFont(font_family,10))
    app.setStyleSheet('QWidget { font-family: "'+font_family+'"; font-size: 13px; }')
    import matplotlib as mpl
    mpl.rcParams['font.family']=['Microsoft YaHei','DejaVu Sans'];mpl.rcParams['axes.unicode_minus']=False
    if selfcheck:
        from scripts.grouping_annotation_20261101 import new_reference
        testroot=OUT/('selfcheck_'+uuid.uuid4().hex);testroot.mkdir(parents=True)
        rows=[dict(review_id='合成A',case_id='synthetic_A',local_expert_grade='A'),dict(review_id='合成B',case_id='synthetic_B',local_expert_grade='B')]
        def loader(row):
            yy,xx=np.indices((80,80));labels=np.zeros((80,80),int)
            for i,(x,y) in enumerate(((25,40),(33,43),(53,35)),1):labels[(xx-x)**2+(yy-y)**2<9]=i
            atoms=[dict(id=f'F{i}',pixels=int((labels==i).sum()),footprint_sha256=hashlib.sha256((labels==i).astype('uint8').tobytes()).hexdigest()) for i in (1,2,3)]
            t=dict(schema='backend_grouping_reference_v1',usage='template',case_id=row['case_id'],local_expert_grade=row['local_expert_grade'],binding=dict(atomic_basis='sampling_partition',atoms=atoms,observation_sha256='a'*64,boundary_digest='b'*64),fragments=dict(coverage='partial',image_groups=[],unknown_atoms=['F1','F2','F3'],excluded_atoms=[]),systems=dict(coverage='partial',accepted=[],unknown_images=[],excluded_images=[]))
            raw=np.exp(-((xx-40)**2+(yy-40)**2)/120)*.5+(labels>0)*.2
            return t,dict(data=raw,residual=(labels>0)*.1,rms=np.full_like(raw,.03),structure_signal_labels=labels,structure_pixel_mask=labels>0,masks={f'F{i}':labels==i for i in (1,2,3)},center=[40,40])
        store=ReviewStore(testroot/'reviews')
    else:
        rows=active_inventory()['records'];loader=load_case;store=ReviewStore(OUT/'reviews')
    statuses=['new']*len(rows) if selfcheck else [store.load(bound_template(row))[2] for row in rows]
    state_names=dict(new='待标',draft='草稿',submitted='已提交')

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__();self.setWindowTitle(f'两层分组标注｜新版{len(rows)}例｜自动续标');self.resize(1640,1000)
            self.building=False;self.record=None;self.revision=None;self.status='new';self.index=-1;self.undo_states=[]
            central=QtWidgets.QWidget();self.setCentralWidget(central);layout=QtWidgets.QVBoxLayout(central)
            top=QtWidgets.QHBoxLayout();layout.addLayout(top)
            previous=QtWidgets.QPushButton('← 上一例');top.addWidget(previous)
            self.selector=QtWidgets.QComboBox();top.addWidget(self.selector,1)
            for i,row in enumerate(rows):self.selector.addItem(f"{i+1}/{len(rows)} · {state_names[statuses[i]]} · {row['review_id']} · 专家{row['local_expert_grade'] or '?'}")
            self.selector.setEditable(True);self.selector.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
            self.selector.completer().setFilterMode(QtCore.Qt.MatchContains)
            following=QtWidgets.QPushButton('下一例 →');top.addWidget(following)
            self.pending=QtWidgets.QPushButton('下一待标例');top.addWidget(self.pending)
            self.progress=QtWidgets.QLabel();top.addWidget(self.progress)
            splitter=QtWidgets.QSplitter();layout.addWidget(splitter,1)
            drawing=QtWidgets.QWidget();dl=QtWidgets.QVBoxLayout(drawing);self.figure=Figure(figsize=(10,7));self.canvas=FigureCanvasQTAgg(self.figure)
            dl.addWidget(NavigationToolbar2QT(self.canvas,self));dl.addWidget(self.canvas,1)
            controls=QtWidgets.QHBoxLayout();dl.addLayout(controls)
            self.outlines=QtWidgets.QCheckBox('分块边界');self.outlines.setChecked(True);controls.addWidget(self.outlines)
            self.numbers=QtWidgets.QCheckBox('数字编号');self.numbers.setChecked(True);controls.addWidget(self.numbers)
            self.by_group=QtWidgets.QCheckBox('按我分的结构着色');controls.addWidget(self.by_group)
            clear_selection=QtWidgets.QPushButton('清除当前选择');controls.addWidget(clear_selection)
            controls.addWidget(QtWidgets.QLabel('残差显示±RMS'));self.limit=QtWidgets.QDoubleSpinBox();self.limit.setRange(1,50);self.limit.setValue(6);controls.addWidget(self.limit)
            self.summary=QtWidgets.QLabel();self.summary.setWordWrap(True);dl.addWidget(self.summary)
            splitter.addWidget(drawing)
            scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);panel=QtWidgets.QWidget();pl=QtWidgets.QVBoxLayout(panel);scroll.setWidget(panel);splitter.addWidget(scroll);splitter.setSizes([1080,480])
            hint=QtWidgets.QLabel('① 点击图上的块或下方列表，可多选。\n② 选属于同一结构的块，点“组成一个结构”。\n③ A例再选结构，添加值得保留的系统方案。\n拿不准保留未知；看不懂的分块可标需细分。');hint.setWordWrap(True);pl.addWidget(hint)
            pl.addWidget(QtWidgets.QLabel('第一层：图上块的归属（测量分区≠物理像）'))
            self.atoms=QtWidgets.QListWidget();self.atoms.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection);self.atoms.setMaximumHeight(170);pl.addWidget(self.atoms)
            self.make_image=QtWidgets.QPushButton('选中的块 → 组成一个结构');pl.addWidget(self.make_image)
            marks=QtWidgets.QHBoxLayout();pl.addLayout(marks)
            for text,mode in [('明确无关','excluded'),('未知/撤销细分','unknown'),('需要细分','needs_split')]:
                b=QtWidgets.QPushButton(text);marks.addWidget(b);b.clicked.connect(lambda checked=False,m=mode:self.act(lambda r:mark_atoms(r,self.selected_atoms(),m)))
            self.complete_fragments=QtWidgets.QCheckBox('本例块的归属已检查完整（允许含未知）');pl.addWidget(self.complete_fragments)
            pl.addWidget(QtWidgets.QLabel('我定义的结构（可多选，两图按组高亮）'))
            self.images=QtWidgets.QListWidget();self.images.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection);self.images.setMaximumHeight(115);pl.addWidget(self.images)
            dissolve=QtWidgets.QPushButton('解散选中结构 → 块回未知（相关系统待重标）');pl.addWidget(dissolve)
            self.system_hint=QtWidgets.QLabel();self.system_hint.setWordWrap(True);pl.addWidget(self.system_hint)
            self.make_system=QtWidgets.QPushButton('选中的结构 → 添加一套系统方案');pl.addWidget(self.make_system)
            self.system_marks=[];im=QtWidgets.QHBoxLayout();pl.addLayout(im)
            for text,mode in [('明确不参与系统','excluded'),('系统关系未知','unknown')]:
                b=QtWidgets.QPushButton(text);im.addWidget(b);self.system_marks.append(b);b.clicked.connect(lambda checked=False,m=mode:self.act(lambda r:mark_images(r,self.selected_images(),m)))
            self.systems=QtWidgets.QListWidget();self.systems.setMaximumHeight(85);pl.addWidget(self.systems)
            self.delete_system=QtWidgets.QPushButton('删除选中的系统方案');pl.addWidget(self.delete_system)
            self.complete_systems=QtWidgets.QCheckBox('本例系统候选已检查完整（A例，可含未知）');pl.addWidget(self.complete_systems)
            pl.addWidget(QtWidgets.QLabel('备注（同源意见可写这里；不强求物理确认）'))
            self.notes=QtWidgets.QPlainTextEdit();self.notes.setMaximumHeight(80);pl.addWidget(self.notes)
            savebar=QtWidgets.QHBoxLayout();pl.addLayout(savebar)
            self.undo_button=QtWidgets.QPushButton('撤销上次操作');savebar.addWidget(self.undo_button)
            self.submit=QtWidgets.QPushButton('提交本例并到下一例');savebar.addWidget(self.submit)
            self.message=QtWidgets.QLabel();self.message.setWordWrap(True);pl.addWidget(self.message);pl.addStretch()
            self.dataset_status=QtWidgets.QLabel('训练参考：提交后在后台更新；这不会启动训练或评级。');self.dataset_status.setWordWrap(True);pl.addWidget(self.dataset_status)
            self.collector=QtCore.QProcess(self);self.collector.setWorkingDirectory(str(ROOT))
            self.collector.setProcessChannelMode(QtCore.QProcess.MergedChannels)
            self.collector.finished.connect(self.collection_finished);self.collect_again=False;self.close_when_collected=False
            self.note_timer=QtCore.QTimer(self);self.note_timer.setSingleShot(True);self.note_timer.setInterval(600)
            self.note_timer.timeout.connect(self.flush_notes)
            self.notes.textChanged.connect(lambda:self.note_timer.start() if not self.building else None)
            self.selector.currentIndexChanged.connect(self.load)
            previous.clicked.connect(lambda:self.selector.setCurrentIndex(max(0,self.index-1)))
            following.clicked.connect(lambda:self.selector.setCurrentIndex(min(len(rows)-1,self.index+1)))
            self.pending.clicked.connect(self.go_pending)
            self.make_image.clicked.connect(self.create_image)
            self.make_system.clicked.connect(lambda:self.act(lambda r:add_system(r,self.selected_images())))
            dissolve.clicked.connect(self.dissolve);self.delete_system.clicked.connect(self.remove_system)
            self.complete_fragments.toggled.connect(lambda v:self.coverage('fragments',v));self.complete_systems.toggled.connect(lambda v:self.coverage('systems',v))
            self.undo_button.clicked.connect(self.undo);self.submit.clicked.connect(self.finish)
            self.atoms.itemSelectionChanged.connect(self.plot);self.images.itemSelectionChanged.connect(self.plot)
            clear_selection.clicked.connect(lambda:(self.atoms.clearSelection(),self.images.clearSelection()))
            for widget in (self.outlines,self.numbers,self.by_group):widget.toggled.connect(self.plot)
            self.limit.valueChanged.connect(self.plot);self.canvas.mpl_connect('button_press_event',self.click)
            initial=next_pending(statuses)
            if initial is None:initial=0
            self.selector.blockSignals(True);self.selector.setCurrentIndex(initial);self.selector.blockSignals(False)
            self.load(initial)

        def error(self,exc):
            self.message.setText('未更改记录：'+str(exc))
            if selfcheck:raise exc
            QtWidgets.QMessageBox.warning(self,'操作未完成',str(exc))

        def selected_atoms(self):return [i.data(QtCore.Qt.UserRole) for i in self.atoms.selectedItems()]
        def selected_images(self):return [i.data(QtCore.Qt.UserRole) for i in self.images.selectedItems()]

        def go_pending(self):
            index=next_pending(statuses,start=self.index)
            if index is not None:self.selector.setCurrentIndex(index)

        def collect_submissions(self):
            if selfcheck:return
            if self.collector.state()!=QtCore.QProcess.NotRunning:
                self.collect_again=True;return
            self.dataset_status.setText('训练参考：正在后台整理已提交内容，可继续标注。')
            self.collector.start(sys.executable,['-X','utf8',str(ROOT/'scripts/prepare_grouping_training_20261101.py')])

        def collection_finished(self,code,*args):
            output=bytes(self.collector.readAllStandardOutput()).decode('utf8',errors='replace')
            ((testroot if selfcheck else OUT)/'last_training_preparation.log').write_text(output,encoding='utf8')
            self.dataset_status.setText('训练参考：已更新；没有启动训练/评级。' if code==0 else '训练参考整理未完成；你的标注已保存，稍后可重试。')
            if self.collect_again:
                self.collect_again=False;self.collect_submissions()
            elif self.close_when_collected:self.close()

        def load(self,index):
            if self.building:return
            try:
                if not self.flush_notes():
                    self.selector.blockSignals(True);self.selector.setCurrentIndex(max(0,self.index));self.selector.blockSignals(False);return
                template,data=loader(rows[index]);record,revision,status=store.load(template)
            except Exception as exc:
                self.selector.blockSignals(True);self.selector.setCurrentIndex(max(0,self.index));self.selector.blockSignals(False);self.error(exc);return
            self.index=index;self.template=template;self.data=data;self.record=record;self.revision=revision;self.status=status;self.undo_states=[]
            self.redraw(reset=True)

        def flush_notes(self):
            self.note_timer.stop()
            if self.record is not None and not self.building and self.notes.toPlainText()!=self.record.get('notes',''):
                return self.act(lambda r:r.update(notes=self.notes.toPlainText()),flush=False)
            return True

        def act(self,operation,flush=True):
            if self.building or self.record is None:return
            try:
                if flush and not self.flush_notes():return False
                changed=deepcopy(self.record);operation(changed);validate_bound_reference(changed,self.template)
                revision=store.save(changed,self.template,expected_revision=self.revision,status='draft')
                self.undo_states.append(deepcopy(self.record));self.record=changed;self.revision=revision;self.status='draft';self.redraw()
                return True
            except Exception as exc:
                self.error(exc);return False

        def create_image(self):
            selected=self.selected_atoms()
            if self.act(lambda r:assign_image(r,selected)):self.atoms.clearSelection()

        def coverage(self,layer,complete):
            if not self.building:self.act(lambda r:r[layer].update(coverage='exhaustive' if complete else 'partial'))

        def dissolve(self):
            selected=self.selected_images()
            if not selected:return self.error(ValueError('先选要解散的结构。'))
            if not selfcheck and QtWidgets.QMessageBox.question(self,'解散结构','块会回到未知；依赖它的系统方案会撤销，历史版本保留。继续？')!=QtWidgets.QMessageBox.Yes:return
            def operation(r):
                for image in selected:remove_image(r,image)
            self.act(operation)

        def remove_system(self):
            item=self.systems.currentItem()
            if item is None:return self.error(ValueError('先选系统方案。'))
            def operation(r):
                r['systems']['accepted']=[h for h in r['systems']['accepted'] if h['id']!=item.data(QtCore.Qt.UserRole)]
                from scripts.grouping_annotation_20261101 import _system_unknown
                _system_unknown(r)
            self.act(operation)

        def undo(self):
            if not self.flush_notes():return
            if not self.undo_states:return
            try:
                previous=self.undo_states[-1];revision=store.save(previous,self.template,expected_revision=self.revision,status='draft')
                self.undo_states.pop();self.record=previous;self.revision=revision;self.status='draft';self.redraw()
            except Exception as exc:self.error(exc)

        def finish(self):
            try:
                if not self.flush_notes():return
                self.revision=store.save(self.record,self.template,expected_revision=self.revision,status='submitted');self.status='submitted';self.redraw()
                self.collect_submissions()
                index=next_pending(statuses,start=self.index)
                if index is not None:self.selector.setCurrentIndex(index)
                elif not selfcheck:QtWidgets.QMessageBox.information(self,'当前清单已提交完','本例已提交，当前清单已全部提交。无需重复标注；仍可回看和修改。')
            except Exception as exc:self.error(exc)

        def redraw(self,reset=False):
            self.building=True;selected_atoms=set(self.selected_atoms());selected_images=set(self.selected_images());self.atoms.clear();self.images.clear();self.systems.clear()
            statuses[self.index]=self.status
            row=rows[self.index]
            self.selector.setItemText(self.index,f"{self.index+1}/{len(rows)} · {state_names[self.status]} · {row['review_id']} · 专家{row['local_expert_grade'] or '?'}")
            self.progress.setText(f"已提交 {statuses.count('submitted')}/{len(rows)}；草稿 {statuses.count('draft')}")
            f=self.record['fragments'];assigned={a:g['id'] for g in f['image_groups'] for a in g['atoms']}
            for number,atom in enumerate(self.template['binding']['atoms'],1):
                aid=atom['id'];state=assigned.get(aid,'无关' if aid in f['excluded_atoms'] else '需细分' if aid in self.record.get('needs_split_atoms',[]) else '未知')
                item=QtWidgets.QListWidgetItem(f"{number} · {aid} · {atom['pixels']}像素 · {state}");item.setData(QtCore.Qt.UserRole,aid);self.atoms.addItem(item);item.setSelected(aid in selected_atoms)
            for g in f['image_groups']:
                item=QtWidgets.QListWidgetItem(g['id']+' = '+', '.join(g['atoms']));item.setData(QtCore.Qt.UserRole,g['id']);self.images.addItem(item);item.setSelected(g['id'] in selected_images)
            for h in self.record['systems']['accepted']:
                item=QtWidgets.QListWidgetItem(h['id']+' = '+', '.join(h['images']));item.setData(QtCore.Qt.UserRole,h['id']);self.systems.addItem(item)
            is_a=self.record.get('local_expert_grade')=='A'
            self.system_hint.setText('第二层：A例，选择上方结构组成值得保留的系统。可保存重叠的替代方案。' if is_a else '第二层：本例不是A，按约定只标碎片归属；系统组合无需判断。')
            for w in [self.make_system,self.delete_system,self.complete_systems,*self.system_marks]:w.setEnabled(is_a)
            self.complete_fragments.setChecked(f['coverage']=='exhaustive');self.complete_systems.setChecked(self.record['systems']['coverage']=='exhaustive')
            self.notes.setPlainText(self.record.get('notes',''));self.undo_button.setEnabled(bool(self.undo_states))
            self.summary.setText(f"{rows[self.index]['review_id']}：{len(self.template['binding']['atoms'])}个可选测量块；你已定义{len(f['image_groups'])}个结构、{len(self.record['systems']['accepted'])}套系统。点击编号块可多选；工具栏平移/缩放启用时暂停分组选取。")
            self.message.setText(('本例已提交；继续修改会保存为新草稿。' if self.status=='submitted' else '操作自动保存草稿；请用“提交本例”确认。')+' 未标保持未知，原识别像素不改。')
            self.building=False;self.plot(reset=reset)

        def plot(self,*args,reset=False):
            if self.building or self.record is None:return
            previous=(self.figure.axes[0].get_xlim(),self.figure.axes[0].get_ylim()) if self.figure.axes and not reset else None
            self.figure.clear();axes=self.figure.subplots(1,2,sharex=True,sharey=True);maps=colormaps()
            raw=normalized(self.data['data'],defaults(False),False)
            residual=np.divide(self.data['residual'],self.data['rms'],out=np.zeros_like(self.data['residual'],dtype=float),where=self.data['rms']>0)
            res=normalized(residual,{**defaults(True),'limit':self.limit.value()},True)
            atoms=self.template['binding']['atoms'];assigned={a:g['id'] for g in self.record['fragments']['image_groups'] for a in g['atoms']}
            selected=set(self.selected_atoms())
            for g in self.record['fragments']['image_groups']:
                if g['id'] in self.selected_images():selected.update(g['atoms'])
            from matplotlib import colormaps as mpl_maps
            palette=mpl_maps['tab20']
            for panel,ax in enumerate(axes):
                ax.imshow(raw if panel==0 else res,origin='lower',cmap=maps['gray' if panel==0 else 'signed'],vmin=0,vmax=1,interpolation='nearest')
                for number,atom in enumerate(atoms,1):
                    aid=atom['id'];mask=self.data['masks'][aid];color=palette((int(assigned[aid][1:])-1)%20) if self.by_group.isChecked() and aid in assigned else palette((number-1)%20)
                    if self.by_group.isChecked() and aid not in assigned:color='#7e9aa8'
                    if self.outlines.isChecked():ax.add_collection(LineCollection(mask_edges(mask),colors=color,linewidths=1.0))
                    if aid in selected:
                        overlay=np.zeros((*mask.shape,4));overlay[mask]=(1.,.88,.03,.4);ax.imshow(overlay,origin='lower',interpolation='nearest')
                        ax.add_collection(LineCollection(mask_edges(mask),colors='#ffff39',linewidths=2))
                    if self.numbers.isChecked():
                        yy,xx=np.nonzero(mask);ax.text(float(xx.mean()),float(yy.mean()),str(number),color='white',fontsize=9,ha='center',va='center',bbox=dict(boxstyle='round,pad=.13',fc='#183343',ec=color,alpha=.87))
                cx,cy=self.data['center'];ax.plot(cx,cy,'+',color='#37d7fa',ms=7);ax.set_title('原图＋同版分块' if panel==0 else '残差＋同版分块');ax.tick_params(labelsize=8)
                if previous:ax.set_xlim(*previous[0]);ax.set_ylim(*previous[1])
                else:
                    half=min(64,max(self.data['data'].shape)/2);ax.set_xlim(cx-half,cx+half);ax.set_ylim(cy-half,cy+half)
            self.figure.tight_layout();self.canvas.draw_idle()

        def click(self,event):
            toolbar=getattr(self.canvas,'toolbar',None)
            if event.inaxes not in self.figure.axes or event.xdata is None or toolbar and toolbar.mode:return
            x,y=int(round(event.xdata)),int(round(event.ydata));shape=self.data['data'].shape
            if not(0<=x<shape[1] and 0<=y<shape[0]):return
            for i,atom in enumerate(self.template['binding']['atoms']):
                if self.data['masks'][atom['id']][y,x]:
                    item=self.atoms.item(i);item.setSelected(not item.isSelected());self.atoms.scrollToItem(item);break

        def closeEvent(self,event):
            try:
                if not self.flush_notes():event.ignore();return
                if self.collector.state()!=QtCore.QProcess.NotRunning:
                    self.close_when_collected=True
                    self.dataset_status.setText('标注已保存，后台参考整理完毕后自动关闭。')
                    event.ignore();return
                event.accept()
            except Exception as exc:self.error(exc);event.ignore()

    viewer=Window();viewer.show();app.processEvents()
    if not selfcheck:print(json.dumps(dict(status='UI_READY',visible=viewer.isVisible(),cases=len(rows),first_case=rows[viewer.index]['review_id'],submitted=statuses.count('submitted')),ensure_ascii=False),flush=True)
    if selfcheck:
        viewer.atoms.item(0).setSelected(True);viewer.atoms.item(1).setSelected(True);viewer.make_image.click();app.processEvents()
        assert len(viewer.record['fragments']['image_groups'])==1
        viewer.images.item(0).setSelected(True);viewer.make_system.click();app.processEvents()
        assert len(viewer.record['systems']['accepted'])==1
        viewer.notes.setPlainText('合成自检：可选同源备注，不是实际样本标注');viewer.flush_notes();viewer.finish();app.processEvents()
        assert viewer.index==1 and not viewer.make_system.isEnabled()
        viewer.atoms.item(0).setSelected(True);viewer.make_image.click();viewer.undo();app.processEvents()
        assert not viewer.record['fragments']['image_groups']
        viewer.selector.setCurrentIndex(0);app.processEvents();assert viewer.status=='submitted'
        viewer.canvas.draw();viewer.grab().save(str(testroot/'synthetic_ui.png'))
        viewer.collector.start(sys.executable,['-c','import time;time.sleep(0.3)'])
        assert viewer.collector.waitForStarted(1000)
        viewer.close();app.processEvents();assert viewer.isVisible() and viewer.close_when_collected
        assert viewer.collector.waitForFinished(2000)
        app.processEvents();assert not viewer.isVisible()
        print(json.dumps(dict(status='synthetic_UI_passed',collector_close_wait_verified=True,test_output=str(testroot),real_user_records_modified=False),ensure_ascii=False),flush=True);return
    sys.exit(app.exec())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-check',action='store_true');args=parser.parse_args();gui(args.self_check)
