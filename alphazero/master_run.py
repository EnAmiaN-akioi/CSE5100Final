import subprocess

def run_script(script_name):
    print(f"\n=== Running {script_name} ===")
    try:
        subprocess.run(["python", script_name], check=True)
    except subprocess.CalledProcessError:
        print(f"{script_name} failed")

if __name__ == "__main__":
    for script in ["train.py", "raw_train.py", "tactical_train.py"]:
        run_script(script)