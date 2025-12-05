import os, sys, json
from vosk import Model

ASR_MODEL_PATH = "vosk-model-small-en-us-0.15"

print("Python exe:", sys.executable)
print("Python version:", sys.version)
print("Current dir:", os.getcwd())
print("Checking model path:", ASR_MODEL_PATH)
print("Exists:", os.path.exists(ASR_MODEL_PATH))
if os.path.exists(ASR_MODEL_PATH):
    print("Listing top-level entries:")
    for name in sorted(os.listdir(ASR_MODEL_PATH)):
        print("  -", name)
    # show file sizes for first 20 files (if many)
    cnt = 0
    for root, dirs, files in os.walk(ASR_MODEL_PATH):
        for f in files[:20]:
            p = os.path.join(root, f)
            try:
                print("file:", p, "size:", os.path.getsize(p))
            except Exception as e:
                print("file:", p, "error getting size:", e)
        break

print("\nAttempting to create Vosk model object...")
try:
    m = Model(ASR_MODEL_PATH)
    print("SUCCESS: Model loaded.")
except Exception as e:
    print("FAILED to create Model() — exception below:")
    import traceback
    traceback.print_exc()
    print("\nHints:")
    print("- Is the model folder complete (contains 'am', 'conf', possibly 'ivector' etc)?")
    print("- If you downloaded a zip, ensure you unzipped correctly and not double-nested.")
    print("- Check vosk version: pip show vosk")
