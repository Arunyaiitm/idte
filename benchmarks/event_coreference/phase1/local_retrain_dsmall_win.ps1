# Issue #8 Phase 1b: retrain D_small (lemma_ce_coref) on ECB+ on a local NVIDIA GPU, native Windows.
# Run in PowerShell:   powershell -ExecutionPolicy Bypass -File .\local_retrain_dsmall_win.ps1
# Needs: NVIDIA driver, internet, ~15 GB disk. Everything goes to %USERPROFILE%\coref_phase1b.
# Re-running is safe: training resumes from the last finished iteration.
#
# Deviations from the published setup (disclosed in Issue #8):
#   - RTX 50-series only: torch 2.7.1+cu128 instead of 2.1.2 (Blackwell, sm_120, needs CUDA 12.8 builds).
#     Older GPUs (RTX 20/30/40, T4 ...) use the pinned torch 2.1.2+cu121, as in the Docker image.
#   - gradient accumulation (chunks of a batch of 20): identical update, less GPU memory.
#   - resume state saved after every iteration.
#   - native Windows instead of Linux.
$ErrorActionPreference = 'Stop'
$OUT = Join-Path $env:USERPROFILE 'coref_phase1b'
New-Item -ItemType Directory -Force -Path (Join-Path $OUT 'logs') | Out-Null
Start-Transcript -Append -Path (Join-Path $OUT 'logs\console.txt') | Out-Null   # full console output is also saved here
function Say($s) { Write-Host "`n==== $s" }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "FAILED: $what" } }

Say '1. GPU check'
nvidia-smi; Check 'nvidia-smi (install/update the NVIDIA driver)'
nvidia-smi | Out-File -Encoding utf8 (Join-Path $OUT 'logs\nvidia_smi.txt')
$freeGB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
Write-Host "Free RAM: $freeGB GB (training needs about 4-5 GB)"
if ($freeGB -lt 6) { Write-Host 'WARNING: less than 6 GB RAM free. Close Chrome/Edge, Teams, games etc., then press Enter (or Ctrl+C to stop).' -ForegroundColor Yellow; Read-Host | Out-Null }

# Pick torch: the pinned 2.1.2 (CUDA 12.1) unless the GPU is Blackwell (compute capability 12+, RTX 50-series)
$cap = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
$name = (nvidia-smi --query-gpu=name --format=csv,noheader | Select-Object -First 1)
if (($cap -and [double]$cap -ge 12) -or ($name -match 'RTX 50')) { $TORCH = 'torch==2.7.1+cu128'; $IDX = 'https://download.pytorch.org/whl/cu128' }
else { $TORCH = 'torch==2.1.2+cu121'; $IDX = 'https://download.pytorch.org/whl/cu121' }
Write-Host "GPU: $name (compute capability $cap) -> $TORCH"

Say "2. Python 3.10 environment (uv 0.5.11; $TORCH; other versions as in the Docker image)"
$env:Path = (Join-Path $env:USERPROFILE '.local\bin') + ';' + $env:Path
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Invoke-RestMethod https://astral.sh/uv/0.5.11/install.ps1 | Invoke-Expression
  $env:Path = (Join-Path $env:USERPROFILE '.local\bin') + ';' + $env:Path
}
$VENV = Join-Path $OUT 'venv'
$PY = Join-Path $VENV 'Scripts\python.exe'
uv venv -q --allow-existing $VENV --python 3.10; Check 'uv venv'
uv pip install -q --python $PY --index-strategy unsafe-best-match `
  --extra-index-url $IDX `
  $TORCH transformers==4.30.2 numpy==1.26.4 scipy==1.11.4 pandas==2.0.3 tqdm==4.66.1 pyhocon==0.3.60
Check 'uv pip install'
& $PY -c "import sys,torch,transformers,numpy;print(sys.version.split()[0],torch.__version__,transformers.__version__,numpy.__version__);assert torch.cuda.is_available(),'CUDA not available';print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0),torch.cuda.get_arch_list());x=torch.randn(1024,1024,device='cuda');print('GPU matmul OK',float((x@x).sum())==float((x@x).sum()));print('GPU memory GB',round(torch.cuda.get_device_properties(0).total_memory/2**30,1))" | Out-Host
Check 'torch CUDA check'
uv pip freeze --python $PY | Out-File -Encoding utf8 (Join-Path $OUT 'logs\pip_freeze.txt')
Write-Host 'ENVIRONMENT OK'

$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText((Join-Path $OUT 'run_step.py'), (@'
# Runs one step with timing, peak GPU memory and a fixed seed. Usage: python run_step.py <step>
import os, sys, time, random
sys.path.insert(0, os.getcwd())
import numpy as np, torch
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

def peak_rss_kb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:  # Windows
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        c = PMC(); c.cb = ctypes.sizeof(c)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize // 1024

step = sys.argv[1]; t = time.time()
if step == 'heuristic':
    from heuristic import lh, lh_oracle
    lh('ecb', threshold=0.05); lh_oracle('ecb', threshold=0.05)
elif step == 'train':
    from training import train_dpos
    train_dpos('ecb', model_name='roberta-base')
elif step in ('eval_lh', 'eval_lh_oracle'):
    heu = step[5:]
    from prediction import save_dpos_scores, get_dpos, predict_with_dpos
    save_dpos_scores('ecb', 'test', './datasets/ecb/scorer/', heu=heu, text_key='bert_sentence', max_sentence_len=512, long=False)
    predict_with_dpos('ecb', 'test', get_dpos('ecb', heu, 'test'), heu=heu)
print('SEED', SEED)
print('ELAPSED_S', round(time.time() - t, 1))
if torch.cuda.is_available():
    print('PEAK_GPU_MB', round(torch.cuda.max_memory_allocated() / 2**20))
print('Maximum resident set size (kbytes):', peak_rss_kb())
'@ -replace "`r`n", "`n"), $utf8)
[IO.File]::WriteAllText((Join-Path $OUT 'run_all.py'), (@'
# Issue #8 Phase 1b: retrain D_small (lemma_ce_coref, roberta-base) on ECB+ on a local NVIDIA GPU,
# native Windows, then evaluate LH + D_small and LH_Ora + D_small on ECB+ test (paper: 80.3 / 85.9).
# Written by local_retrain_dsmall_win.ps1 and run with the venv's Python. Re-running resumes training.
import hashlib, io, os, re, shutil, subprocess, sys, time, urllib.request, zipfile

OUT = sys.argv[1]
PY = sys.executable
COMMIT = '55cc6185b5ae901d9f5375bc90cb96820aa38581'
MENTION_MAP_SHA256 = 'ca85fc26c5ee584533c640f360970ce5be2932c074443dea1c54d2179ac6bb7b'
REPO = os.path.join(OUT, 'lemma_ce_coref')
LOGS = os.path.join(OUT, 'logs'); os.makedirs(LOGS, exist_ok=True)
ENV = dict(os.environ, PYTHONPATH=REPO, PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
           TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',   # torch>=2.6 default; we only load our own files
           HF_HUB_DISABLE_SYMLINKS_WARNING='1')

PATCH_INF = r"""--- a/prediction.py
+++ b/prediction.py
@@ -38,9 +38,9 @@
 
 
 def predict_trained_model(mention_map, model_name, linear_weights_path, test_pairs, text_key='bert_doc', max_sentence_len=1024, long=True):
-    device = torch.device('cuda:0')
+    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
     device_ids = list(range(1))
-    linear_weights = torch.load(linear_weights_path)
+    linear_weights = torch.load(linear_weights_path, map_location='cpu')
     scorer_module = CrossEncoder(is_training=False, model_name=model_name, long=long,
                                       linear_weights=linear_weights).to(device)
     parallel_model = torch.nn.DataParallel(scorer_module, device_ids=device_ids)
@@ -75,7 +75,7 @@
     linear_weights_path = dpos_folder + "/linear.chkpt"
     bert_path = dpos_folder + '/bert'
 
-    scores_ab, scores_ba, pairs = predict_trained_model(evt_mention_map, bert_path, linear_weights_path, test_pairs, text_key, max_sentence_len, long=True)
+    scores_ab, scores_ba, pairs = predict_trained_model(evt_mention_map, bert_path, linear_weights_path, test_pairs, text_key, max_sentence_len, long=long)
 
     predictions = (scores_ab + scores_ba)/2
 
"""
PATCH_TRN = r"""--- a/training.py
+++ b/training.py
@@ -13,7 +13,7 @@
     mention_map = pickle.load(open(dataset_folder + "/mention_map.pkl", 'rb'))
     evt_mention_map = {m_id: m for m_id, m in mention_map.items() if m['men_type'] == 'evt'}
 
-    device = torch.device('cuda:0')
+    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
     device_ids = list(range(1))
     train_mp_mpt, _ = pickle.load(open(dataset_folder + '/lh_oracle/mp_mp_t_train.pkl', 'rb'))
     dev_mp_mpt, _ = pickle.load(open(dataset_folder + '/lh_oracle/mp_mp_t_dev.pkl', 'rb'))
@@ -28,7 +28,7 @@
     dev_labels = [1] * len(tps_dev) + [0] * len(fps_dev)
 
     # model_name = 'roberta-base'
-    scorer_module = CrossEncoder(is_training=True, model_name=model_name).to(device)
+    scorer_module = CrossEncoder(is_training=True, model_name=model_name, long='longformer' in model_name).to(device)
 
     parallel_model = torch.nn.DataParallel(scorer_module, device_ids=device_ids)
     parallel_model.module.to(device)
@@ -69,7 +69,25 @@
     train_labels = torch.FloatTensor(train_labels)
     dev_labels = torch.LongTensor(dev_labels)
 
-    for n in range(n_iters):
+    # Reproduction additions (Issue #8), both off by default:
+    #   ACCUM_STEPS=k  splits each batch into k equal chunks and accumulates gradients before the
+    #                  single optimizer step, so each update equals the full-batch update (less GPU memory).
+    #   RESUME_DIR=d   saves model, optimizer and RNG states after every iteration and resumes from them.
+    accum_steps = int(os.environ.get('ACCUM_STEPS', '1'))
+    resume_dir = os.environ.get('RESUME_DIR')
+    start_iter = 0
+    if resume_dir and os.path.exists(os.path.join(resume_dir, 'state.pt')):
+        state = torch.load(os.path.join(resume_dir, 'state.pt'), map_location='cpu')
+        parallel_model.module.load_state_dict(state['model'])
+        optimizer.load_state_dict(state['optimizer'])
+        random.setstate(state['py_rng'])
+        torch.set_rng_state(state['torch_rng'])
+        if torch.cuda.is_available() and state['cuda_rng'] is not None:
+            torch.cuda.set_rng_state_all(state['cuda_rng'])
+        start_iter = state['iteration'] + 1
+        print(f'Resumed after iteration {state["iteration"]}')
+
+    for n in range(start_iter, n_iters):
         train_indices = list(range(len(train_pairs)))
         random.shuffle(train_indices)
         iteration_loss = 0.
@@ -79,20 +97,26 @@
             optimizer.zero_grad()
             batch_indices = train_indices[i: i + new_batch_size]
 
-            scores_ab = forward_ab(parallel_model, train_ab, device, batch_indices)
-            scores_ba = forward_ab(parallel_model, train_ba, device, batch_indices)
+            chunk = -(-len(batch_indices) // accum_steps)
+            loss = 0.
+            for c in range(0, len(batch_indices), chunk):
+                chunk_indices = batch_indices[c: c + chunk]
+                scores_ab = forward_ab(parallel_model, train_ab, device, chunk_indices)
+                scores_ba = forward_ab(parallel_model, train_ba, device, chunk_indices)
 
-            batch_labels = train_labels[batch_indices].reshape((-1, 1)).to(device)
+                batch_labels = train_labels[chunk_indices].reshape((-1, 1)).to(device)
 
-            scores_mean = (scores_ab + scores_ba) / 2
+                scores_mean = (scores_ab + scores_ba) / 2
 
-            loss = bce_loss(scores_mean, batch_labels)
+                # BCELoss is a mean, so weighting each chunk by its share gives the full-batch loss
+                chunk_loss = bce_loss(scores_mean, batch_labels) * (len(chunk_indices) / len(batch_indices))
 
-            loss.backward()
+                chunk_loss.backward()
+                loss += chunk_loss.item()
 
             optimizer.step()
 
-            iteration_loss += loss.item()
+            iteration_loss += loss
 
         print(f'Iteration {n} Loss:', iteration_loss / len(train_pairs))
         # iteration accuracy
@@ -114,6 +138,17 @@
             parallel_model.module.model.save_pretrained(scorer_folder + '/bert')
             parallel_model.module.tokenizer.save_pretrained(scorer_folder + '/bert')
             print(f'saved model at {n}')
+        if resume_dir:
+            os.makedirs(resume_dir, exist_ok=True)
+            torch.save({'iteration': n,
+                        'model': parallel_model.module.state_dict(),
+                        'optimizer': optimizer.state_dict(),
+                        'py_rng': random.getstate(),
+                        'torch_rng': torch.get_rng_state(),
+                        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
+                       os.path.join(resume_dir, 'state.tmp'))
+            os.replace(os.path.join(resume_dir, 'state.tmp'), os.path.join(resume_dir, 'state.pt'))
+            print(f'resume state saved after iteration {n}')
 
     scorer_folder = working_folder + '/scorer/'
     if not os.path.exists(scorer_folder):
"""

def say(s): print('\n==== ' + s, flush=True)

if os.name == 'nt':  # ask Windows not to sleep while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

def apply_patch(patch, root):
    """Strict unified-diff applier: every hunk must match the file exactly once."""
    files = re.split(r'^--- a/', patch, flags=re.M)[1:]
    for f in files:
        name = f.split('\n', 1)[0].strip()
        path = os.path.join(root, name)
        text = open(path, encoding='utf-8', newline='').read()
        nl = '\r\n' if '\r\n' in text else '\n'
        for hunk in re.split(r'^@@[^\n]*@@\n', f, flags=re.M)[1:]:
            old, new = [], []
            for line in hunk.split('\n'):
                if line.startswith('+++') or line == '':
                    if line == '': old.append(''); new.append('')
                    continue
                tag, body = line[0], line[1:]
                if tag in ' -': old.append(body)
                if tag in ' +': new.append(body)
            while old and old[-1] == '' and new and new[-1] == '': old.pop(); new.pop()
            o, n = nl.join(old), nl.join(new)
            assert text.count(o) == 1, f'patch hunk does not match exactly once in {name}'
            text = text.replace(o, n)
        open(path, 'w', encoding='utf-8', newline='').write(text)
        print('patched', name)

def run(step, log, extra_env=None, tee=False):
    cmd = [PY, os.path.join(OUT, 'run_step.py'), step]
    env = dict(ENV, **(extra_env or {}))
    with open(os.path.join(LOGS, log), 'a', encoding='utf-8') as lf:
        p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in p.stdout:
            lf.write(line); lf.flush()
            if tee: sys.stdout.write(line); sys.stdout.flush()
        return p.wait()

def show(log, pattern):
    for line in open(os.path.join(LOGS, log), encoding='utf-8', errors='replace').read().replace('\r', '\n').split('\n'):
        if re.search(pattern, line): print(line)

say('3. Pinned method code + checksum of the preprocessed ECB+ data')
shutil.rmtree(REPO, ignore_errors=True)
url = f'https://github.com/ahmeshaf/lemma_ce_coref/archive/{COMMIT}.zip'
data = urllib.request.urlopen(url).read()
print('downloaded', url, len(data), 'bytes')
with zipfile.ZipFile(io.BytesIO(data)) as z:
    z.extractall(OUT)
os.replace(os.path.join(OUT, f'lemma_ce_coref-{COMMIT}'), REPO)
h = hashlib.sha256(open(os.path.join(REPO, 'datasets', 'ecb', 'mention_map.pkl'), 'rb').read()).hexdigest()
print('mention_map.pkl', h); assert h == MENTION_MAP_SHA256, 'mention_map.pkl checksum mismatch'

say('4. Patches (CPU/long fix in prediction.py; accumulation + resume in training.py); delete shipped outputs')
apply_patch(PATCH_INF, REPO); apply_patch(PATCH_TRN, REPO)
ecb = os.path.join(REPO, 'datasets', 'ecb')
for f in os.listdir(ecb):
    if f.endswith('.keyfile'): os.remove(os.path.join(ecb, f))
for d in ('lh', 'lh_oracle', 'dpos', 'scorer'):
    shutil.rmtree(os.path.join(ecb, d), ignore_errors=True)
for d in ('lh', 'lh_oracle', 'dpos'):
    os.makedirs(os.path.join(ecb, d))

say('5. Heuristic pairs (seconds). Expect test LH 3517 TP / 2058 FP')
open(os.path.join(LOGS, 'heuristic_ecb.log'), 'w').close()
if run('heuristic', 'heuristic_ecb.log') != 0:
    print(open(os.path.join(LOGS, 'heuristic_ecb.log'), encoding='utf-8').read()[-4000:]); sys.exit(1)
show('heuristic_ecb.log', r'^(train|dev|test|After transitive closure)$|true positives|false positives|ELAPSED|Maximum')

say('6. TRAIN D_small: 10 iterations, batch 20 in accumulated chunks (about 3-5 h). Log: ' + os.path.join(LOGS, 'train_dsmall_ecb.log'))
# 8 GB GPU: 4 chunks of 5 first; on out-of-memory retry with 5 chunks of 4, then 10 of 2.
# Each retry resumes from the last finished iteration; the update is the same for any chunk count.
trained = False
for k in ('4', '5', '10'):
    with open(os.path.join(LOGS, 'train_dsmall_ecb.log'), 'a', encoding='utf-8') as lf:
        lf.write(f'---- ACCUM_STEPS={k} ({time.ctime()})\n')
    rc = run('train', 'train_dsmall_ecb.log', {'ACCUM_STEPS': k, 'RESUME_DIR': os.path.join(OUT, 'resume')}, tee=True)
    if rc == 0: trained = True; break
    tail = open(os.path.join(LOGS, 'train_dsmall_ecb.log'), encoding='utf-8', errors='replace').read()[-20000:]
    if 'out of memory' not in tail:
        print('Training failed (not out-of-memory). Paste the end of logs/train_dsmall_ecb.log to Claude.'); sys.exit(1)
    print(f'Out of GPU memory with ACCUM_STEPS={k}; retrying with more chunks.')
if not trained:
    print('Out of memory even with 10 chunks. Tell Claude.'); sys.exit(1)
shutil.copytree(os.path.join(ecb, 'scorer'), os.path.join(OUT, 'model'), dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('chk_*'))

say('7. Evaluate on ECB+ test (paper: LH + D_small 80.3, LH_Ora + D_small 85.9)')
for step, log in (('eval_lh', 'lh_dsmall_ecb_test.log'), ('eval_lh_oracle', 'lhora_dsmall_ecb_test.log')):
    open(os.path.join(LOGS, log), 'w').close()
    if run(step, log) != 0:
        print(open(os.path.join(LOGS, log), encoding='utf-8').read()[-4000:]); sys.exit(1)
    show(log, r'^& |Test |ELAPSED|PEAK')

say('8. Results bundle (key files, scores, logs; no text, no model weights)')
# Required: what score_phase1b.sh needs. Optional: heuristic-only key files, written only by predict(),
# which this run does not call.
required = ['evt_gold_test.keyfile', 'evt_gold_dpos_lh.keyfile', 'evt_gold_dpos_lh_oracle.keyfile',
            'dpos/test_lh_pairs.pkl', 'dpos/test_lh_scores_ab.pkl', 'dpos/test_lh_scores_ba.pkl',
            'dpos/test_lh_oracle_pairs.pkl', 'dpos/test_lh_oracle_scores_ab.pkl', 'dpos/test_lh_oracle_scores_ba.pkl']
optional = ['evt_gold_lh_test.keyfile', 'evt_gold_lh_oracle_test.keyfile']
missing = [f for f in required if not os.path.exists(os.path.join(ecb, f))]
if missing: print('Missing outputs (evaluation did not finish?):', missing); sys.exit(1)
zpath = os.path.join(OUT, 'phase1b_results.zip')
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in required + [f for f in optional if os.path.exists(os.path.join(ecb, f))]:
        b = open(os.path.join(ecb, f), 'rb').read()
        if f.endswith('.keyfile'): b = b.replace(b'\r\n', b'\n')   # Windows text mode wrote CRLF
        z.writestr(f, b)
    for f in sorted(os.listdir(LOGS)):
        z.write(os.path.join(LOGS, f), 'logs/' + f)
home = os.path.expanduser('~')   # OneDrive moves the Desktop on many Windows installs
desk = next((d for d in (os.path.join(home, 'OneDrive', 'Desktop'), os.path.join(home, 'Desktop')) if os.path.isdir(d)), '')
if os.path.isdir(desk):
    shutil.copy(zpath, desk); print('Copied to your Desktop: phase1b_results.zip')
print('\nDone. Send phase1b_results.zip to Claude (also at ' + zpath + ').')
'@ -replace "`r`n", "`n"), $utf8)

# '| Out-Host' routes Python's output through PowerShell so the transcript (logs\console.txt) records it
& $PY -u (Join-Path $OUT 'run_all.py') $OUT | Out-Host
Check 'run_all.py'
Stop-Transcript | Out-Null
