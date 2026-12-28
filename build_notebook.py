"""Rebuild the portable Colab notebook from experiment.py."""
from pathlib import Path
import json

intro = """# PandaPickCube · Практика 2
Выберите в Colab GPU T4. Настройте один из пяти опытов. Перед запуском укажите, куда сохранять результаты. До отключения временной среды проверьте наличие архива и весов.
"""
install = """%pip install -q -U "jax[cuda12]"
%pip install -q "playground[learning]==0.1.0" "rsl-rl-lib==6.1.0" "mujoco==3.5.0" "mujoco-mjx==3.5.0" "imageio[ffmpeg]" tensorboard matplotlib
"""
options = """NAME = 'baseline' # @param ["baseline","max_iters_500","box_target_strong","qpos_strong","short_250"]
SAVE_TO_DRIVE = False # @param {type:"boolean"}
# При повторной оценке укажите полный путь к существующему каталогу с весами.
EXISTING = None
"""
launch = """from google.colab import files
from datetime import datetime, timezone
from IPython.display import Image, display

stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
run_id = NAME + '_' + stamp
local = Path('/content/PhysicalAI') / run_id
local.mkdir(parents=True, exist_ok=False)
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    base = Path('/content/drive/MyDrive/PhysicalAI') / run_id
    for subdir in ['logs', 'results']:
        (base / subdir).mkdir(parents=True, exist_ok=False)
        (local / subdir).symlink_to(base / subdir, target_is_directory=True)
else:
    base = local
print('Каталог запуска', base, flush=True)
os.chdir(local)
archive = run(NAME, EXISTING)
result_dir = base / 'results' / NAME
print((result_dir/'summary.json').read_text())
print((result_dir/'episodes.csv').read_text())
display(Image(filename=str(result_dir/'reward.png')))
print('Архив',archive)
if not SAVE_TO_DRIVE:
    files.download(archive)
"""

def build():
    cells = []
    for i, s in enumerate([intro,install,options,Path('experiment.py').read_text(encoding='utf8'),launch]):
        cell = dict(cell_type='code' if i else 'markdown', metadata={}, source=s.splitlines(True))
        if i:
            cell.update(outputs=[], execution_count=None)
            if i != 1:
                compile(s, 'cell'+str(i), 'exec')
        cells.append(cell)
    nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4'),
              kernelspec=dict(display_name='Python 3', name='python3')), nbformat=4, nbformat_minor=0)
    Path('train.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')

if __name__ == '__main__':
    build()
