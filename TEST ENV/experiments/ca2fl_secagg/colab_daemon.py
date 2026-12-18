import subprocess, time, os, pathlib, datetime
from IPython.display import clear_output
REPO = '/content/Nakamoto-Satoshi'; BR = 'ca2fl-secagg'
QUEUE = pathlib.Path(REPO) / 'TEST ENV/experiments/ca2fl_secagg/colab_queue.txt'
LOGS = pathlib.Path('/content/joblogs'); LOGS.mkdir(exist_ok=True)
if not os.path.exists(REPO):
    subprocess.run(['git', 'clone', '-q', '-b', BR, 'https://github.com/mohamedelsayed0001/Nakamoto-Satoshi.git', REPO])
os.makedirs(REPO + '/data', exist_ok=True)
setup = subprocess.Popen("pip -q install pyyaml nbformat nbclient ipykernel > /content/joblogs/_setup.log 2>&1; "
    "python -c \"import torchvision; torchvision.datasets.CIFAR10('/content/Nakamoto-Satoshi/data', download=True)\" >> /content/joblogs/_setup.log 2>&1; echo SETUP_DONE >> /content/joblogs/_setup.log", shell=True)
jobs = {}
while True:
    subprocess.run(f'git -C {REPO} fetch -q origin {BR} && git -C {REPO} reset -q --hard origin/{BR}', shell=True)
    if QUEUE.exists() and 'SETUP_DONE' in open('/content/joblogs/_setup.log').read():
        for line in QUEUE.read_text().splitlines():
            if '\t' not in line or line.startswith('#'): continue
            jid, cmd = line.split('\t', 1)
            if jid not in jobs and not (LOGS / f'{jid}.log').exists():   # never restart a job (daemon re-runs)
                f = open(LOGS / f'{jid}.log', 'w')
                jobs[jid] = subprocess.Popen(cmd, shell=True, cwd=REPO + '/TEST ENV', stdout=f, stderr=subprocess.STDOUT)
    clear_output(wait=True)
    head = subprocess.run(f'git -C {REPO} log --oneline -1', shell=True, capture_output=True, text=True).stdout.strip()
    print('DAEMON', datetime.datetime.now().strftime('%H:%M:%S'), '| head', head)
    print('setup:', open('/content/joblogs/_setup.log').read()[-300:])
    for f in sorted(LOGS.glob('*.log')):                              # jobs of an earlier daemon in this runtime
        if f.stem not in jobs and f.stem != '_setup':
            print(f'===== JOB {f.stem} (earlier daemon)\n' + f.read_text(errors='replace')[-800:])
    for jid, p in jobs.items():
        st = 'running' if p.poll() is None else f'exit {p.returncode}'
        tail = open(LOGS / f'{jid}.log', errors='replace').read()[-1500:]
        print(f'===== JOB {jid}: {st}\n{tail}')
    time.sleep(45)
