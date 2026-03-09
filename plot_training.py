"""
plot_training.py — View Training Progress
==========================================
Reads the live CSV log from training and plots reward + win rate curves.

Usage:
  python plot_training.py           # Plot current training data
  python plot_training.py --live    # Auto-refresh every 5s alongside training
"""

import os
import glob
import argparse
import numpy as np


CSV_LOG = "logs/training_live.csv"


def read_csv_log():
    """Read the training CSV log file."""
    timesteps = []
    rewards = []
    win_rates = []
    wins = []
    losses = []
    
    if not os.path.exists(CSV_LOG):
        return timesteps, rewards, win_rates, wins, losses
    
    try:
        with open(CSV_LOG, 'r') as f:
            header = f.readline()  # Skip header
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 6:
                    try:
                        timesteps.append(int(parts[0]))
                        rewards.append(float(parts[1]))
                        win_rates.append(float(parts[2]) * 100)  # Convert to %
                        wins.append(int(parts[3]))
                        losses.append(int(parts[4]))
                    except ValueError:
                        continue
    except:
        pass
    
    return timesteps, rewards, win_rates, wins, losses


def plot(live=False):
    """Plot training curves."""
    import matplotlib
    if live:
        matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    
    plt.style.use('dark_background')
    
    if live:
        plt.ion()
        fig, axes = plt.subplots(2, 1, figsize=(13, 8))
        fig.suptitle('Cuphead RL Training Progress (Live)', fontsize=16, color='cyan')
        
        print("📊 Live plot open! Refreshing every 5 seconds...")
        print(f"   Reading from: {CSV_LOG}")
        print("   Close plot window or Ctrl+C to stop.\n")
        
        try:
            while True:
                if not plt.fignum_exists(fig.number):
                    break
                
                for ax in axes:
                    ax.clear()
                
                timesteps, rewards, win_rates, wins, losses = read_csv_log()
                
                if not timesteps:
                    fig.text(0.5, 0.5, 'Waiting for training data...\n'
                             '(Start training with: python train.py)', 
                             ha='center', va='center', fontsize=14, color='yellow')
                    plt.pause(5)
                    continue
                
                # Reward plot
                axes[0].plot(timesteps, rewards, color='lime', linewidth=1.5)
                axes[0].set_xlabel('Timesteps')
                axes[0].set_ylabel('Avg Reward (50 ep)')
                axes[0].set_title(f'Episode Reward — Latest: {rewards[-1]:.1f}')
                axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.3)
                axes[0].grid(True, alpha=0.3)
                
                # Win rate plot
                axes[1].plot(timesteps, win_rates, color='cyan', linewidth=1.5)
                axes[1].set_xlabel('Timesteps')
                axes[1].set_ylabel('Win Rate %')
                total_w = wins[-1] if wins else 0
                total_l = losses[-1] if losses else 0
                axes[1].set_title(
                    f'Win Rate — Latest: {win_rates[-1]:.1f}% '
                    f'({total_w}W / {total_l}L)'
                )
                axes[1].set_ylim(-5, 105)
                axes[1].axhline(y=90, color='gold', linestyle='--', alpha=0.5, label='90% target')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
                
                # Stats line
                fig.texts = [t for t in fig.texts if t != fig._suptitle]
                
                print(f"  📈 Step {timesteps[-1]:,} | "
                      f"Reward: {rewards[-1]:.1f} | "
                      f"Win Rate: {win_rates[-1]:.1f}% | "
                      f"{total_w}W/{total_l}L")
                
                try:
                    plt.tight_layout(rect=[0, 0, 1, 0.95])
                except:
                    pass
                
                plt.pause(5)
                
        except KeyboardInterrupt:
            print("\nPlot closed by user.")
        finally:
            try:
                plt.close()
            except:
                pass
    
    else:
        # Static plot
        timesteps, rewards, win_rates, wins, losses = read_csv_log()
        
        if not timesteps:
            print("❌ No training data found!")
            print(f"   Expected CSV at: {CSV_LOG}")
            print("   Train first with: python train.py --fresh")
            return
        
        fig, axes = plt.subplots(2, 1, figsize=(13, 8))
        fig.suptitle('Cuphead RL Training Progress', fontsize=16)
        
        axes[0].plot(timesteps, rewards, color='lime', linewidth=1.5)
        axes[0].set_xlabel('Timesteps')
        axes[0].set_ylabel('Avg Reward (50 ep)')
        axes[0].set_title(f'Episode Reward')
        axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.3)
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(timesteps, win_rates, color='cyan', linewidth=1.5)
        axes[1].set_xlabel('Timesteps')
        axes[1].set_ylabel('Win Rate %')
        axes[1].set_ylim(-5, 105)
        axes[1].axhline(y=90, color='gold', linestyle='--', alpha=0.5, label='90% target')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        total_w = wins[-1] if wins else 0
        total_l = losses[-1] if losses else 0
        print(f"\n📊 Training Stats:")
        print(f"   Steps: {timesteps[-1]:,}")
        print(f"   Latest Reward: {rewards[-1]:.1f}")
        print(f"   Latest Win Rate: {win_rates[-1]:.1f}%")
        print(f"   Total: {total_w}W / {total_l}L")
        
        plt.tight_layout()
        plt.savefig('training_progress.png', dpi=150)
        print(f"   Saved to: training_progress.png")
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training progress")
    parser.add_argument("--live", action="store_true",
                        help="Auto-refresh every 5 seconds")
    args = parser.parse_args()
    
    plot(live=args.live)
