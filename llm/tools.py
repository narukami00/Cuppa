import os
import subprocess
import threading
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CSV_LOG = os.path.join(BASE_DIR, "logs/training_live.csv")

# Stored process handle for graph windows so we can close them reliably.
_graph_process = None

def _is_process_running(script_name):
    """Helper to check if a specific python script is running via WMIC."""
    try:
        result = subprocess.run(
            f'wmic process where "name=\'python.exe\' and commandline like \'%{script_name}%\'" get processid',
            shell=True, capture_output=True, text=True
        )
        # If wmic finds it, it outputs something like 'ProcessId \n 1234 \n'. If not, usually 'No Instance(s) Available.'
        return "No Instance" not in result.stdout and sum(1 for line in result.stdout.strip().split('\n') if line.strip().isdigit()) > 0
    except:
        return False

def get_training_status():
    """Reads the live CSV log and returns a summary string of the current training performance."""
    if not os.path.exists(CSV_LOG):
        return "No training data found yet. Is train.py running?"
        
    try:
        with open(CSV_LOG, 'r') as f:
            lines = f.readlines()
            if len(lines) < 2: # No data, just header
                return "Not enough data recorded yet."
            
            last_line = lines[-1].strip().split(',')
            if len(last_line) >= 5:
                timesteps = int(last_line[0])
                reward = float(last_line[1])
                win_rate = float(last_line[2]) * 100
                wins = int(last_line[3])
                losses = int(last_line[4])
                
                status_str = f"Training Status: {timesteps:,} timesteps. Latest Reward: {reward:.1f}. Win Rate: {win_rate:.1f}% ({wins}W / {losses}L)."
                if not _is_process_running("train.py"):
                    status_str += " (Note: Training is currently STOPPED)."
                return status_str
            return "Failed to parse training log format."
    except Exception as e:
        return f"Error reading training log: {e}"

def show_training_graph():
    """Opens the training graph in its own independent console window."""
    global _graph_process
    if _graph_process is not None and _graph_process.poll() is None:
        return "The graph window is already open."

    _graph_process = subprocess.Popen(
        [sys.executable, "plot_training.py"],
        cwd=BASE_DIR,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )
    return "Training graph opened in a new window." 

def run_simulation(difficulty="medium_hard", callback=None):
    """Starts a live simulation of the trained agent and streams results back via callback."""
    if _is_process_running("play_trained.py"):
        return "Are you blind? The simulation is already running!"
        
    def run_sim():
        env_vars = os.environ.copy()
        env_vars["PYTHONIOENCODING"] = "utf-8"
        env_vars["PYTHONUNBUFFERED"] = "1"
        process = subprocess.Popen(
            [sys.executable, "play_trained.py", "--difficulty", difficulty],
            cwd=BASE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            env=env_vars,
            bufsize=1
        )
        
        current_episode = 1
        total_episodes = 1
        
        # Read the output line by line as it happens
        for line in iter(process.stdout.readline, ''):
            clean_line = line.strip()
            print(clean_line) # Still print to main console for debugging
            
            if "--- Episode" in clean_line:
                try:
                    # example: "--- Episode 2/3 ---"
                    parts = clean_line.split(" ")[2].split("/")
                    current_episode = int(parts[0])
                    total_episodes = int(parts[1])
                except Exception:
                    pass
            
            # If the user provided a callback, send game results back to Cuppa
            if callback:
                if "Results:" in clean_line:
                    callback(f"SIMULATION UPDATE: {clean_line}")
                elif "WON!" in clean_line or "LOST" in clean_line:
                    # Only do individual match commentary if it's NOT the final episode
                    if current_episode < total_episodes:
                        callback(f"SIMULATION UPDATE: {clean_line}")
                
        process.stdout.close()
        process.wait()
        
    t = threading.Thread(target=run_sim)
    t.daemon = True
    t.start()
    return f"I am booting up the simulation on {difficulty} difficulty now. Watch the screen!"

def start_training(difficulty="medium_hard", timesteps=5000000):
    """Starts a new training session in a visible command prompt."""
    if _is_process_running("train.py"):
        return "Hey genius, training is ALREADY running right now. Stop it first if you want to restart."
        
    def run_train():
        # Open a new visible cmd window on Windows
        cmd = f'start cmd /k "venv\\Scripts\\activate && python train.py --difficulty {difficulty} --timesteps {timesteps}"'
        subprocess.Popen(cmd, shell=True, cwd=BASE_DIR)
        
    t = threading.Thread(target=run_train)
    t.daemon = True
    t.start()
    return f"I have started the training process for {timesteps:,} timesteps on {difficulty}. A new terminal window should have opened."

def backup_model():
    """Creates a backup of the latest trained model."""
    import shutil
    import time
    
    model_path = os.path.join(BASE_DIR, "models", "cuphead_ppo_latest.zip")
    if not os.path.exists(model_path):
        return "No trained model found to backup."
        
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(BASE_DIR, "models", f"cuphead_ppo_backup_{timestamp}.zip")
    
    try:
        shutil.copy2(model_path, backup_path)
        return f"Successfully backed up the model to models/cuphead_ppo_backup_{timestamp}.zip"
    except Exception as e:
        return f"Failed to backup model: {e}"

def stop_training():
    """Stops any running train.py process."""
    if not _is_process_running("train.py"):
        return "I can't stop training when NOTHING is training, Einstein."
        
    try:
        # On Windows, kill python processes running 'train.py'
        subprocess.run(
            'wmic process where "name=\'python.exe\' and commandline like \'%train.py%\'" delete', 
            shell=True, capture_output=True
        )
        return "I have forcefully killed the active training process."
    except Exception as e:
        return f"Failed to stop training: {e}"

def show_live_graph():
    """Opens the live-updating training graph in its own independent console window."""
    global _graph_process
    if _graph_process is not None and _graph_process.poll() is None:
        return "The live graph window is already open."

    _graph_process = subprocess.Popen(
        [sys.executable, "plot_training.py", "--live"],
        cwd=BASE_DIR,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )
    return "Live training graph opened in a new window. It refreshes every 5 seconds."

def close_training_graph():
    """Closes the graph window that was opened by show_training_graph or show_live_graph."""
    global _graph_process
    if _graph_process is None or _graph_process.poll() is not None:
        _graph_process = None
        return "No graph window is currently open."

    try:
        _graph_process.terminate()
        try:
            _graph_process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            _graph_process.kill()
            _graph_process.wait()
        _graph_process = None
        return "Graph window closed."
    except Exception as e:
        # Last-resort: kill by WMIC in case the handle is stale
        try:
            subprocess.run(
                'wmic process where "name=\'python.exe\' and commandline like \'%plot_training.py%\'" delete',
                shell=True, capture_output=True
            )
            _graph_process = None
            return "Graph window forcefully closed."
        except Exception as e2:
            return f"Failed to close graph: {e2}"

