import os
import subprocess
import threading
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CSV_LOG = os.path.join(BASE_DIR, "logs/training_live.csv")

# Stored process handle for graph windows so we can close them reliably.
_graph_process = None
ALLOWED_DIFFICULTIES = {"easy", "medium", "medium_hard", "pre_hard", "hard"}


def _tool_log(event, **fields):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    details = " | ".join(f"{k}={fields[k]}" for k in sorted(fields))
    if details:
        print(f"[TOOLS {timestamp}] {event} | {details}")
    else:
        print(f"[TOOLS {timestamp}] {event}")

def _normalize_difficulty(difficulty):
    value = str(difficulty).strip().lower()
    if value in ALLOWED_DIFFICULTIES:
        return value
    return None


def _coerce_positive_int(value, default):
    try:
        out = int(value)
        if out > 0:
            return out
    except Exception:
        pass
    return default


def _is_process_running(script_name):
    """Helper to check if a specific python script is running via WMIC."""
    try:
        result = subprocess.run(
            f'wmic process where "name=\'python.exe\' and commandline like \'%{script_name}%\'" get processid',
            shell=True, capture_output=True, text=True
        )
        # If wmic finds it, it outputs something like 'ProcessId \n 1234 \n'. If not, usually 'No Instance(s) Available.'
        is_running = "No Instance" not in result.stdout and sum(1 for line in result.stdout.strip().split('\n') if line.strip().isdigit()) > 0
        _tool_log("process_check", script=script_name, running=is_running)
        return is_running
    except Exception as e:
        _tool_log("process_check_error", script=script_name, error=repr(e))
        return False


def get_training_status():
    """Reads the live CSV log and returns a summary string of the current training performance."""
    _tool_log("get_training_status_start", csv_log=CSV_LOG)
    if not os.path.exists(CSV_LOG):
        result = "No training data found yet. Is train.py running?"
        _tool_log("get_training_status_done", result=result)
        return result

    try:
        with open(CSV_LOG, 'r') as f:
            lines = f.readlines()
            if len(lines) < 2:  # No data, just header
                result = "Not enough data recorded yet."
                _tool_log("get_training_status_done", rows=len(lines), result=result)
                return result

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
                _tool_log("get_training_status_done", timesteps=timesteps, reward=reward, win_rate=f"{win_rate:.2f}")
                return status_str
            result = "Failed to parse training log format."
            _tool_log("get_training_status_done", result=result, raw_columns=len(last_line))
            return result
    except Exception as e:
        result = f"Error reading training log: {e}"
        _tool_log("get_training_status_error", error=repr(e))
        return result


def show_training_graph():
    """Opens the training graph in its own independent console window."""
    global _graph_process
    _tool_log("show_training_graph_start")

    if _graph_process is not None and _graph_process.poll() is None:
        result = "The graph window is already open."
        _tool_log("show_training_graph_done", result=result, pid=_graph_process.pid)
        return result

    # If handle was lost but process still exists, treat as already open.
    if _is_process_running("plot_training.py"):
        result = "The graph window is already open."
        _tool_log("show_training_graph_done", result=result, stale_handle=True)
        return result

    _graph_process = subprocess.Popen(
        [sys.executable, "plot_training.py"],
        cwd=BASE_DIR,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )
    result = "Training graph opened in a new window."
    _tool_log("show_training_graph_done", result=result, pid=_graph_process.pid)
    return result


def run_simulation(difficulty="medium_hard", callback=None):
    """Starts a live simulation of the trained agent and streams results back via callback."""
    normalized_difficulty = _normalize_difficulty(difficulty)
    if not normalized_difficulty:
        result = f"Invalid difficulty '{difficulty}'. Allowed: {', '.join(sorted(ALLOWED_DIFFICULTIES))}."
        _tool_log("run_simulation_invalid_args", difficulty=difficulty, result=result)
        return result

    _tool_log("run_simulation_start", difficulty=normalized_difficulty, has_callback=bool(callback))
    if _is_process_running("play_trained.py"):
        result = "Are you blind? The simulation is already running!"
        _tool_log("run_simulation_done", result=result)
        return result

    def run_sim():
        try:
            env_vars = os.environ.copy()
            env_vars["PYTHONIOENCODING"] = "utf-8"
            env_vars["PYTHONUNBUFFERED"] = "1"
            process = subprocess.Popen(
                [sys.executable, "play_trained.py", "--difficulty", normalized_difficulty],
                cwd=BASE_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='replace',
                env=env_vars,
                bufsize=1
            )
            _tool_log("run_simulation_process_started", pid=process.pid, difficulty=normalized_difficulty)

            current_episode = 1
            total_episodes = 1

            # Read the output line by line as it happens
            for line in iter(process.stdout.readline, ''):
                clean_line = line.strip()
                print(clean_line)  # Still print to main console for debugging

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
            _tool_log("run_simulation_process_finished", pid=process.pid, returncode=process.returncode)
        except Exception as e:
            _tool_log("run_simulation_thread_error", error=repr(e), difficulty=normalized_difficulty)

    t = threading.Thread(target=run_sim)
    t.daemon = True
    t.start()
    result = f"I am booting up the simulation on {normalized_difficulty} difficulty now. Watch the screen!"
    _tool_log("run_simulation_done", result=result)
    return result


def start_training(difficulty="medium_hard", timesteps=5000000):
    """Starts a new training session in a visible command prompt."""
    normalized_difficulty = _normalize_difficulty(difficulty)
    if not normalized_difficulty:
        result = f"Invalid difficulty '{difficulty}'. Allowed: {', '.join(sorted(ALLOWED_DIFFICULTIES))}."
        _tool_log("start_training_invalid_args", difficulty=difficulty, result=result)
        return result

    try:
        safe_timesteps = int(timesteps)
    except Exception:
        safe_timesteps = -1
    if safe_timesteps <= 0:
        result = f"Invalid timesteps '{timesteps}'. It must be a positive integer."
        _tool_log("start_training_invalid_args", timesteps=timesteps, result=result)
        return result

    _tool_log("start_training_start", difficulty=normalized_difficulty, timesteps=safe_timesteps)
    if _is_process_running("train.py"):
        result = "Hey genius, training is ALREADY running right now. Stop it first if you want to restart."
        _tool_log("start_training_done", result=result)
        return result

    def run_train():
        try:
            # Open a new visible cmd window on Windows
            cmd = f'start cmd /k "venv\\Scripts\\activate && python train.py --difficulty {normalized_difficulty} --timesteps {safe_timesteps}"'
            _tool_log("start_training_spawn", cmd=cmd)
            subprocess.Popen(cmd, shell=True, cwd=BASE_DIR)
        except Exception as e:
            _tool_log("start_training_spawn_error", error=repr(e))

    t = threading.Thread(target=run_train)
    t.daemon = True
    t.start()
    result = f"I have started the training process for {safe_timesteps:,} timesteps on {normalized_difficulty}. A new terminal window should have opened."
    _tool_log("start_training_done", result=result)
    return result


def backup_model():
    """Creates a backup of the latest trained model."""
    import shutil

    _tool_log("backup_model_start")
    model_path = os.path.join(BASE_DIR, "models", "cuphead_ppo_latest.zip")
    if not os.path.exists(model_path):
        result = "No trained model found to backup."
        _tool_log("backup_model_done", result=result)
        return result

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(BASE_DIR, "models", f"cuphead_ppo_backup_{timestamp}.zip")

    try:
        shutil.copy2(model_path, backup_path)
        result = f"Successfully backed up the model to models/cuphead_ppo_backup_{timestamp}.zip"
        _tool_log("backup_model_done", result=result, backup_path=backup_path)
        return result
    except Exception as e:
        result = f"Failed to backup model: {e}"
        _tool_log("backup_model_error", error=repr(e), backup_path=backup_path)
        return result


def stop_training():
    """Stops any running train.py process."""
    _tool_log("stop_training_start")
    if not _is_process_running("train.py"):
        result = "I can't stop training when NOTHING is training, Einstein."
        _tool_log("stop_training_done", result=result)
        return result

    try:
        # On Windows, kill python processes running 'train.py'
        result_proc = subprocess.run(
            'wmic process where "name=\'python.exe\' and commandline like \'%train.py%\'" delete',
            shell=True, capture_output=True, text=True
        )
        result = "I have forcefully killed the active training process."
        _tool_log("stop_training_done", result=result, returncode=result_proc.returncode)
        if result_proc.stdout:
            _tool_log("stop_training_stdout", stdout=result_proc.stdout.strip())
        if result_proc.stderr:
            _tool_log("stop_training_stderr", stderr=result_proc.stderr.strip())
        return result
    except Exception as e:
        result = f"Failed to stop training: {e}"
        _tool_log("stop_training_error", error=repr(e))
        return result


def show_live_graph():
    """Opens the live-updating training graph in its own independent console window."""
    global _graph_process
    _tool_log("show_live_graph_start")
    if _graph_process is not None and _graph_process.poll() is None:
        result = "The live graph window is already open."
        _tool_log("show_live_graph_done", result=result, pid=_graph_process.pid)
        return result

    if _is_process_running("plot_training.py"):
        result = "A graph window is already open. Close it first if you want to switch modes."
        _tool_log("show_live_graph_done", result=result, stale_handle=True)
        return result

    _graph_process = subprocess.Popen(
        [sys.executable, "plot_training.py", "--live"],
        cwd=BASE_DIR,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )
    result = "Live training graph opened in a new window. It refreshes every 5 seconds."
    _tool_log("show_live_graph_done", result=result, pid=_graph_process.pid)
    return result


def close_training_graph():
    """Closes the graph window that was opened by show_training_graph or show_live_graph."""
    global _graph_process
    _tool_log("close_training_graph_start")
    if _graph_process is None or _graph_process.poll() is not None:
        _graph_process = None
        if not _is_process_running("plot_training.py"):
            result = "No graph window is currently open."
            _tool_log("close_training_graph_done", result=result)
            return result
        try:
            subprocess.run(
                'wmic process where "name=\'python.exe\' and commandline like \'%plot_training.py%\'" delete',
                shell=True, capture_output=True
            )
            result = "Graph window forcefully closed."
            _tool_log("close_training_graph_done", result=result, fallback="wmic_no_handle")
            return result
        except Exception as e:
            result = f"Failed to close graph: {e}"
            _tool_log("close_training_graph_error", error=repr(e), fallback="wmic_no_handle")
            return result

    try:
        pid = _graph_process.pid
        _graph_process.terminate()
        try:
            _graph_process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            _graph_process.kill()
            _graph_process.wait()
        _graph_process = None
        result = "Graph window closed."
        _tool_log("close_training_graph_done", result=result, pid=pid)
        return result
    except Exception as e:
        # Last-resort: kill by WMIC in case the handle is stale
        try:
            subprocess.run(
                'wmic process where "name=\'python.exe\' and commandline like \'%plot_training.py%\'" delete',
                shell=True, capture_output=True
            )
            _graph_process = None
            result = "Graph window forcefully closed."
            _tool_log("close_training_graph_done", result=result, fallback="wmic", error=repr(e))
            return result
        except Exception as e2:
            result = f"Failed to close graph: {e2}"
            _tool_log("close_training_graph_error", error=repr(e2), original_error=repr(e))
            return result
