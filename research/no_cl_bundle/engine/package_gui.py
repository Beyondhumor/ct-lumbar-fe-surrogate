"""Chinese desktop front end for the self-contained DHI ROM research package.

The GUI starts the packaged worker, never imports the historical application.
Its --smoke mode creates withdrawn widgets and validates configuration without
writing files, starting ANSYS, or opening a browser.
"""
from pathlib import Path
from datetime import datetime
import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import webbrowser


LEVELS = ('L3_L4', 'L4_L5')
FIELDS = ('a', 'c', 'n', 'o')
BASE = {'L3_L4': {'a': 10., 'c': 8., 'n': 35., 'o': 35.},
        'L4_L5': {'a': 12., 'c': 8., 'n': 34., 'o': 34.}}
MODES = {'model': '仅生成几何模型', 'rom': 'ROM对照：10 N·m纯力矩，四向弯曲',
         'study': '研究工况：500 N＋7.5 N·m，站立及四向弯曲',
         'both': 'ROM对照＋研究工况'}
DEFAULT_ANSYS = 'external_data/ANSYS241.exe'


def dhi(values):
    return (values['a'] + values['c']) / (values['n'] + values['o'])


def validate_measurements(payload):
    values = payload.get('measurements', payload)
    if not isinstance(values, dict) or set(values) != set(LEVELS):
        raise ValueError('参数必须同时包含 L3_L4 和 L4_L5。')
    result = {}
    for level in LEVELS:
        if not isinstance(values[level], dict) or set(values[level]) != set(FIELDS):
            raise ValueError(level.replace('_', '–') + ' 需要 a、c、n、o 四项。')
        result[level] = {key: float(values[level][key]) for key in FIELDS}
        if any(not math.isfinite(v) or v <= 0 for v in result[level].values()):
            raise ValueError('所有指标必须是有限正数，单位为 mm。')
        if not 0 < dhi(result[level]) < 1:
            raise ValueError('DHI必须在0和1之间；请输入长度（mm），不要输入百分数。')
    return {'measurements': result}


class Application:
    def __init__(self, root, smoke=False):
        self.root = Path(root).resolve()
        self.smoke = smoke
        self.window = tk.Tk()
        if smoke:
            self.window.withdraw()
        self.window.title('SpineDHI ROM · L3–L5 自动建模与计算')
        height = min(850, max(650, self.window.winfo_screenheight() - 90))
        self.window.geometry(f'1020x{height}')
        self.window.minsize(900, min(680, height))
        self.events = queue.Queue()
        self.state = {'busy': False, 'process': None, 'output': None, 'source': None}
        self.settings = self.read_settings()
        self.settings_dirty = set()
        self.controls = []
        self.values = {}
        self.calculations = {}
        self.mode = tk.StringVar(value='rom')
        self.status = tk.StringVar(value='就绪：填写参数或载入示例。')
        self.result_path = tk.StringVar(value='结果将保存在本程序的 results 文件夹。')
        self.mode_note = tk.StringVar()
        self.ansys_status = tk.StringVar()
        self.auto_open = tk.BooleanVar(value=False)
        self.example = tk.StringVar()
        self.example_paths = {}
        self._build()
        self._update_ansys_status()
        self._update_mode()
        self.refresh()
        self._restore_latest()
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        if not smoke:
            self.window.after(120, self._pump)

    def read_settings(self):
        path = self.root / 'settings.json'
        if path.exists():
            try:
                value = json.loads(path.read_text(encoding='utf-8-sig'))
                if isinstance(value, dict):
                    return value
            except (ValueError, OSError):
                pass
        return {'ansys_executable': DEFAULT_ANSYS}

    def save_settings(self):
        path = self.root / 'settings.json'
        # Preserve fields updated elsewhere since the GUI was opened.
        current = {}
        if path.exists():
            try:
                value = json.loads(path.read_text(encoding='utf-8-sig'))
                if isinstance(value, dict):
                    current.update(value)
            except (ValueError, OSError):
                pass
        for key in self.settings_dirty:
            current[key] = self.settings[key]
        path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding='utf-8')
        self.settings = current
        self.settings_dirty.clear()

    def _build(self):
        style = ttk.Style(self.window)
        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('.', font=('Microsoft YaHei', 10))
        style.configure('Title.TLabel', font=('Microsoft YaHei', 19, 'bold'))
        style.configure('Section.TLabelframe.Label', font=('Microsoft YaHei', 10, 'bold'))
        style.configure('Note.TLabel', foreground='#4b6476')
        style.configure('Primary.TButton', padding=(12, 7))
        shell = ttk.Frame(self.window)
        shell.pack(fill='both', expand=True)
        canvas = tk.Canvas(shell, highlightthickness=0)
        scrollbar = ttk.Scrollbar(shell, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        page = ttk.Frame(canvas, padding=(22, 16))
        item = canvas.create_window((0, 0), window=page, anchor='nw')
        page.bind('<Configure>', lambda event: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda event: canvas.itemconfigure(item, width=event.width))
        self.window.bind_all('<MouseWheel>', self._mousewheel, add='+')
        self.canvas = canvas
        self.page = page
        ttk.Label(page, text='L3–L5 DHI 自动建模与ROM计算', style='Title.TLabel').pack(anchor='w')
        ttk.Label(page, text='输入 a、c、n、o（mm），DHI=(a+c)/(n+o)。相对基准调整平均盘高，保留骨形与楔形高度差。',
                  style='Note.TLabel', wraplength=920).pack(anchor='w', pady=(7, 12))

        input_box = ttk.LabelFrame(page, text='DHI输入', padding=12, style='Section.TLabelframe')
        input_box.pack(fill='x')
        grid = ttk.Frame(input_box)
        grid.pack(anchor='w')
        headings = ['节段', 'a / mm', 'c / mm', 'n / mm', 'o / mm', 'DHI / 相对盘高']
        for col, title in enumerate(headings):
            ttk.Label(grid, text=title).grid(row=0, column=col, padx=(4, 16), pady=(0, 6), sticky='w')
        for row, level in enumerate(LEVELS, 1):
            self.values[level] = {}
            ttk.Label(grid, text=level.replace('_', '–')).grid(row=row, column=0, padx=4, pady=6, sticky='w')
            for col, key in enumerate(FIELDS, 1):
                value = tk.StringVar(value=str(BASE[level][key]))
                self.values[level][key] = value
                entry = ttk.Entry(grid, textvariable=value, width=11)
                entry.grid(row=row, column=col, padx=(4, 16), pady=6)
                self.controls.append((entry, 'normal'))
                value.trace_add('write', self.refresh)
            self.calculations[level] = tk.StringVar()
            ttk.Label(grid, textvariable=self.calculations[level], width=26).grid(row=row, column=5, padx=4, sticky='w')
        tools = ttk.Frame(input_box)
        tools.pack(fill='x', pady=(9, 0))
        examples = self.root / 'examples'
        if examples.exists():
            for path in sorted(examples.glob('*.json')):
                self.example_paths[path.stem] = path
        ttk.Label(tools, text='示例').pack(side='left', padx=(0, 6))
        combo = ttk.Combobox(tools, textvariable=self.example, values=list(self.example_paths), state='readonly', width=24)
        combo.pack(side='left', padx=(0, 9))
        combo.bind('<<ComboboxSelected>>', lambda event: self.load_example())
        self.controls.append((combo, 'readonly'))
        for label, callback in [('读入JSON', self.load), ('保存JSON', self.save), ('恢复基准', lambda: self.apply_input(BASE))]:
            button = ttk.Button(tools, text=label, command=callback)
            button.pack(side='left', padx=(0, 8))
            self.controls.append((button, 'normal'))

        option_box = ttk.LabelFrame(page, text='计算选项', padding=12, style='Section.TLabelframe')
        option_box.pack(fill='x', pady=12)
        for key, text in MODES.items():
            button = ttk.Radiobutton(option_box, text=text, value=key, variable=self.mode, command=self._update_mode)
            button.pack(anchor='w', pady=2)
            self.controls.append((button, 'normal'))
        ttk.Label(option_box, textvariable=self.mode_note, style='Note.TLabel', wraplength=900).pack(anchor='w', pady=(8, 0))
        ttk.Label(page, text='材料线弹性；连接整体分段线性，先判定只拉/只压状态，再按完整荷载一步求解。\n'
                  '健康ROM仅作对照，不保证每个DHI都在健康范围内；本程序用于同一参考骨形的DHI研究，尚未完成临床与组织应力验证。',
                  foreground='#805b22', wraplength=920).pack(anchor='w', pady=(0, 8))

        launch_bar = ttk.Frame(page)
        launch_bar.pack(fill='x', pady=(2, 8))
        self.build_button = ttk.Button(launch_bar, text='仅生成几何模型', style='Primary.TButton', command=lambda: self.start('model'))
        self.build_button.pack(side='left', padx=(0, 10))
        self.run_button = ttk.Button(launch_bar, text='生成并计算', style='Primary.TButton', command=lambda: self.start(self.mode.get()))
        self.run_button.pack(side='left', padx=(0, 10))
        self.controls.extend([(self.build_button, 'normal'), (self.run_button, 'normal')])
        ttk.Checkbutton(launch_bar, text='完成后打开报告', variable=self.auto_open).pack(side='left', padx=6)
        view_bar = ttk.Frame(page)
        view_bar.pack(fill='x', pady=(0, 7))
        for text, callback in [('打开三维模型', self.open_model), ('打开报告', self.open_report), ('打开结果文件夹', self.open_folder)]:
            ttk.Button(view_bar, text=text, command=callback).pack(side='left', padx=(0, 10))
        settings_button = ttk.Button(view_bar, text='设置ANSYS路径', command=self.select_ansys)
        settings_button.pack(side='left', padx=(0, 10))
        self.controls.append((settings_button, 'normal'))
        ttk.Label(page, textvariable=self.ansys_status, style='Note.TLabel', wraplength=920).pack(anchor='w')
        ttk.Label(page, textvariable=self.status, wraplength=920).pack(anchor='w', pady=(9, 3))
        ttk.Label(page, textvariable=self.result_path, style='Note.TLabel', wraplength=920).pack(anchor='w', pady=(0, 6))
        log_box = ttk.Frame(page)
        log_box.pack(fill='both', expand=True)
        self.log = tk.Text(log_box, height=12, wrap='word', font=('Consolas', 10), background='#f7fafc', relief='solid', borderwidth=1)
        self.log.pack(side='left', fill='both', expand=True)
        log_scroll = ttk.Scrollbar(log_box, command=self.log.yview)
        log_scroll.pack(side='right', fill='y')
        self.log.configure(yscrollcommand=log_scroll.set)

    def refresh(self, *args):
        for level, values in self.values.items():
            try:
                parsed = {key: float(value.get()) for key, value in values.items()}
                if any(not math.isfinite(v) or v <= 0 for v in parsed.values()):
                    raise ValueError()
                ratio = dhi(parsed)
                self.calculations[level].set(f'{ratio:.6f} / {ratio/dhi(BASE[level]):.4f}')
            except (ValueError, ZeroDivisionError):
                self.calculations[level].set('请输入有效正数')

    def _mousewheel(self, event):
        if hasattr(self, 'log') and event.widget == self.log:
            return
        if event.delta:
            self.canvas.yview_scroll(-int(event.delta/120), 'units')

    def collect(self):
        return validate_measurements({'measurements': {d: {key: value.get() for key, value in self.values[d].items()} for d in LEVELS}})

    def apply_input(self, payload):
        values = validate_measurements(payload)['measurements']
        for level in LEVELS:
            for key in FIELDS:
                self.values[level][key].set(f'{values[level][key]:.12g}')

    def load_example(self):
        path = self.example_paths.get(self.example.get())
        if path:
            self._load_path(path)

    def _load_path(self, path):
        try:
            self.apply_input(json.loads(Path(path).read_text(encoding='utf-8-sig')))
            self.status.set('已读入参数：' + Path(path).name)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            messagebox.showerror('参数读取失败', str(exc), parent=self.window)

    def load(self):
        filename = filedialog.askopenfilename(parent=self.window, initialdir=self.root/'inputs', filetypes=[('DHI参数', '*.json')])
        if filename:
            self._load_path(filename)

    def save(self):
        try:
            payload = self.collect()
        except (ValueError, TypeError) as exc:
            messagebox.showerror('输入错误', str(exc), parent=self.window)
            return
        filename = filedialog.asksaveasfilename(parent=self.window, initialdir=self.root/'inputs',
            initialfile='DHI输入_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.json',
            defaultextension='.json', filetypes=[('DHI参数', '*.json')])
        if filename:
            try:
                Path(filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
                self.status.set('参数已保存：' + str(filename))
            except OSError as exc:
                messagebox.showerror('保存失败', str(exc), parent=self.window)

    def _update_mode(self):
        notes = {'model': '生成几何、网格及预览，不启动ANSYS；计算模式才输出各工况的CDB、DB与RST文件。',
                 'rom': '四向纯力矩10 N·m；与既定ROM参考值比较，不为新DHI重新拟合材料。',
                 'study': '500 N采用上端面面积分配的竖直荷载；研究工况不套用10 N·m的ROM验收条件。',
                 'both': '先做10 N·m纯力矩四向ROM对照，再做500 N及500 N＋7.5 N·m研究工况。'}
        self.mode_note.set(notes[self.mode.get()])

    def _update_ansys_status(self):
        path = Path(self.settings.get('ansys_executable', DEFAULT_ANSYS))
        self.ansys_status.set('ANSYS：' + ('已找到 ' if path.is_file() else '未找到，请设置路径 ') + str(path))

    def select_ansys(self):
        current = Path(self.settings.get('ansys_executable', DEFAULT_ANSYS))
        filename = filedialog.askopenfilename(parent=self.window, title='选择Mechanical APDL求解器',
            initialdir=current.parent if current.parent.exists() else self.root,
            filetypes=[('ANSYS求解器', 'ANSYS*.exe'), ('可执行程序', '*.exe')])
        if filename:
            self.settings['ansys_executable'] = str(Path(filename).resolve())
            self.settings_dirty.add('ansys_executable')
            try:
                self.save_settings()
            except OSError as exc:
                messagebox.showerror('设置保存失败', str(exc), parent=self.window)
            self._update_ansys_status()

    def get_command(self, input_path, mode):
        if mode not in MODES:
            raise ValueError('Unknown calculation mode')
        return [str(self.root/'runtime/python.exe'), '-E', '-s', '-B', '-u', '-X', 'utf8',
                str(self.root/'engine/package_runner.py'), '--config', str(input_path), '--mode', mode]

    def _append(self, line):
        self.log.insert('end', line)
        self.log.see('end')
        if int(self.log.index('end-1c').split('.')[0]) > 7000:
            self.log.delete('1.0', '1000.0')

    def _set_busy(self, busy):
        self.state['busy'] = busy
        for widget, idle_state in self.controls:
            widget.configure(state='disabled' if busy else idle_state)

    def start(self, mode):
        if self.state['busy']:
            return
        try:
            payload = self.collect()
            exe = self.root/'runtime/python.exe'
            runner = self.root/'engine/package_runner.py'
            if not exe.is_file() or not runner.is_file():
                raise ValueError('程序文件不完整，请使用完整程序包。')
            if mode != 'model' and not Path(self.settings.get('ansys_executable', DEFAULT_ANSYS)).is_file():
                raise ValueError('未找到ANSYS求解器，请先点击“设置ANSYS路径”。')
            for name in ['inputs', 'logs', 'results', 'cache/temp', 'cache/matplotlib']:
                (self.root/name).mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            path = self.root/'inputs'/('DHI_'+stamp+'.json')
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            command = self.get_command(path, mode)
        except (ValueError, TypeError, OSError) as exc:
            messagebox.showerror('无法启动', str(exc), parent=self.window)
            return
        self.state.update(output=None, source=None, process=None)
        self._set_busy(True)
        self.log.delete('1.0', 'end')
        self._append('输入文件：'+str(path)+'\n模式：'+MODES[mode]+'\n')
        self.status.set('正在生成模型，请保留窗口。')
        self.result_path.set('日志：'+str(self.root/'logs'/('run_'+stamp+'.log')))
        environment = dict(os.environ)
        environment['PATH'] = os.pathsep.join(str(self.root/p) for p in ['runtime', 'runtime/Library/bin', 'runtime/DLLs'])+os.pathsep+environment.get('PATH', '')
        environment.update(TEMP=str(self.root/'cache/temp'), TMP=str(self.root/'cache/temp'),
                           MPLCONFIGDIR=str(self.root/'cache/matplotlib'))
        started = time.monotonic()
        def worker():
            try:
                with (self.root/'logs'/('run_'+stamp+'.log')).open('w', encoding='utf-8') as logfile:
                    process = subprocess.Popen(command, cwd=self.root, env=environment,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    self.state['process'] = process
                    for line in process.stdout:
                        logfile.write(line)
                        logfile.flush()
                        self.events.put(('line', line))
                    code = process.wait()
                self.events.put(('done', (code, time.monotonic()-started, mode)))
            except Exception as exc:
                self.events.put(('line', '\n启动失败：'+str(exc)+'\n'))
                self.events.put(('done', (1, time.monotonic()-started, mode)))
        threading.Thread(target=worker, daemon=True).start()

    def parse_line(self, line, persist=True):
        text = line.strip()
        if text.startswith('OUTPUT='):
            candidate = Path(text[7:].strip()).resolve()
            try:
                relative = candidate.relative_to((self.root/'results').resolve())
            except ValueError:
                return
            # Helpers also print OUTPUT for their internal working folders.
            # Only the runner's top-level result may become the GUI target;
            # the folder need not exist when that first progress line arrives.
            if len(relative.parts) != 1:
                return
            self.state['output'] = candidate
            self.result_path.set('结果目录：'+str(self.state['output']))
            if persist:
                try:
                    self.settings['last_result'] = str(self.state['output'].relative_to(self.root))
                    self.settings_dirty.add('last_result')
                    self.save_settings()
                except (ValueError, OSError):
                    pass
        elif text.startswith('SOURCE='):
            self.state['source'] = Path(text[7:].strip())

    def _pump(self):
        for _ in range(200):
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'line':
                self._append(value)
                self.parse_line(value)
            elif kind == 'done':
                code, elapsed, mode = value
                self._set_busy(False)
                self.state['process'] = None
                if code == 0:
                    self.status.set(f'已完成，用时 {elapsed:.0f} 秒。请查看模型和报告中的检查结果。')
                    self._append('\n完成。健康ROM范围内的项数请以报告为准。\n')
                    if self.auto_open.get():
                        self.open_model() if mode == 'model' else self.open_report()
                else:
                    self.status.set('运行未完成或数值检查未通过，已保留日志和原生文件。')
                    self._append(f'\n运行返回码 {code}，请查看上方日志和结果目录。\n')
        self.window.after(120, self._pump)

    def _restore_latest(self):
        saved = self.settings.get('last_result')
        if saved:
            path = Path(saved)
            if not path.is_absolute():
                path = self.root/path
            if path.is_dir():
                self.state['output'] = path
                self.result_path.set('最近结果：'+str(path))

    def open_model(self):
        output, source = self.state['output'], self.state['source']
        options = ([output/'model/model_preview.html', output/'model_preview.html'] if output else [])
        options += [source/'model_preview.html'] if source else []
        for path in options:
            if path.is_file():
                webbrowser.open(path.resolve().as_uri())
                return
        messagebox.showinfo('模型预览', '当前模型预览尚未生成。请先建模，或查看日志中的进度。', parent=self.window)

    def open_report(self):
        output = self.state['output']
        if output and (output/'report.html').is_file():
            webbrowser.open((output/'report.html').resolve().as_uri())
        else:
            messagebox.showinfo('计算报告', '当前结果报告尚未生成。请先完成建模或计算。', parent=self.window)

    def open_folder(self):
        path = self.state['output'] or self.root/'results'
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))

    def close(self):
        if self.state['busy']:
            messagebox.showinfo('仍在运行', '建模或计算仍在运行，请保留窗口直到完成。结果和日志会持续保存。', parent=self.window)
            return
        self.window.destroy()

    def smoke_check(self):
        self.window.update_idletasks()
        payload = self.collect()
        assert payload == {'measurements': BASE}
        assert len(self.controls) >= 17
        assert set(MODES) == {'model', 'rom', 'study', 'both'}
        self.apply_input({'measurements': {d: {k: v*1.02 if k in ['a', 'c'] else v for k, v in values.items()} for d, values in BASE.items()}})
        changed = self.collect()
        assert all(abs(dhi(changed['measurements'][d])/dhi(BASE[d])-1.02) < 1e-12 for d in LEVELS)
        self.apply_input(BASE)
        command = self.get_command(self.root/'inputs/smoke.json', 'rom')
        assert command[-2:] == ['--mode', 'rom'] and str(self.root) in command[0]
        self.parse_line('OUTPUT='+str(self.root/'results/smoke'), persist=False)
        self.parse_line('OUTPUT='+str(self.root/'results/smoke/internal/condensed'), persist=False)
        self.parse_line('SOURCE='+str(self.root/'results/smoke/model'), persist=False)
        assert self.state['output'] == self.root/'results/smoke'
        result = {'passed': True, 'root': str(self.root), 'measurement_fields': 8,
                  'mode_keys': list(MODES), 'example_count': len(self.example_paths),
                  'scrollable_layout': True, 'native_solver_started': False,
                  'files_written': False, 'nested_helper_output_ignored': True,
                  'worker_command': command}
        self.window.destroy()
        return result


def launch(root=None, smoke=False):
    application = Application(root or Path(__file__).resolve().parent.parent, smoke=smoke)
    if smoke:
        return application.smoke_check()
    application.window.mainloop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path)
    parser.add_argument('--smoke', action='store_true')
    arguments = parser.parse_args()
    result = launch(arguments.root, arguments.smoke)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
