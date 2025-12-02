#!/usr/bin/env python3

import threading
import time
import psutil
import numpy as np
import matplotlib.pyplot as plt
import csv
import datetime
from contextlib import ContextDecorator
import logging

# Suppress codecarbon logs to keep console clean
logging.getLogger("codecarbon").disabled = True

try:
    from codecarbon import EmissionsTracker
    HAS_CODECARBON = True
except ImportError:
    HAS_CODECARBON = False

try:
    import pynvml
    HAS_GPU = True
except ImportError:
    HAS_GPU = False

class SystemProfiler(ContextDecorator):
    def __init__(self, interval=0.5, monitor_cpu=True, monitor_gpu=True,
                 plot_output=None, print_report=False,
                 measure_carbon=True,
                 save_csv=True, csv_tag=None):
        """
        Enhanced Profiler with Adaptive Plotting.
        """
        self.interval = interval
        self.monitor_cpu = monitor_cpu
        self.monitor_gpu = monitor_gpu and HAS_GPU
        self.plot_output = plot_output
        self.print_report = print_report
        self.measure_carbon = measure_carbon and HAS_CODECARBON
        self.save_csv = save_csv
        self.csv_tag = csv_tag

        # Carbon Tracker Setup
        self._carbon_tracker = None
        if self.measure_carbon:
            try:
                self._carbon_tracker = EmissionsTracker(
                    measure_power_secs=interval,
                    save_to_file=False,
                    log_level='error'
                )
            except Exception as e:
                print(f"[Profiler] CodeCarbon init failed: {e}")
                self.measure_carbon = False

        self._stop_event = threading.Event()
        self._thread = None
        self.samples = {
            "time": [],
            "cpu": [],
            "ram": [],
            "gpu_util": [],
            "gpu_mem": []
        }
        self.start_time = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def start(self):
        if self.measure_carbon and self._carbon_tracker:
            self._carbon_tracker.start()

        self.start_time = time.time()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        print(f"[Profiler] Started monitoring (Interval: {self.interval}s)...")

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join()

        emissions = 0.0
        if self.measure_carbon and self._carbon_tracker:
            emissions = self._carbon_tracker.stop()

        self._finalize(emissions)

    def _monitor_loop(self):
        if self.monitor_gpu:
            try:
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except:
                self.monitor_gpu = False

        while not self._stop_event.is_set():
            t = time.time() - self.start_time

            # CPU / RAM
            cpu_util = psutil.cpu_percent(interval=None)
            ram_info = psutil.virtual_memory()
            ram_used_mb = ram_info.used / 1024 / 1024

            # GPU
            gpu_util = 0.0
            gpu_mem = 0.0
            if self.monitor_gpu:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpu_util = util.gpu
                    gpu_mem = mem.used / 1024 / 1024
                except:
                    pass

            self.samples["time"].append(t)
            self.samples["cpu"].append(cpu_util)
            self.samples["ram"].append(ram_used_mb)
            self.samples["gpu_util"].append(gpu_util)
            self.samples["gpu_mem"].append(gpu_mem)

            time.sleep(self.interval)

        if self.monitor_gpu:
            try:
                pynvml.nvmlShutdown()
            except:
                pass

    def _finalize(self, emissions):
        duration = time.time() - self.start_time

        # Save CSV
        if self.save_csv:
            timestamp = datetime.datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
            tag = f"_{self.csv_tag}" if self.csv_tag else ""
            filename = f"profiling{tag}_{timestamp}.csv"

            # Use raw sampling data for CSV
            with open(filename, 'w', newline='') as f:
                writer = csv.writer(f)
                # Updated Header: Added carbon_emissions_kg_total
                header = ["time", "cpu_percent", "ram_mb", "gpu_util", "gpu_mem_mb", "carbon_emissions_kg_total"]
                writer.writerow(header)

                # We replicate the final total emission value across all rows or just store it once.
                # A common pattern is to just put the accumulated value in the last row or a separate metadata file.
                # Here, for simplicity in a single file, I'll add the *current total* emissions to every row
                # (which is the final value since we only get it at stop())
                # Or better: leave it blank for time-series rows and add a summary row at the end?
                # Let's add the final total to every row for easy parsing without seeking.

                rows = zip(
                    self.samples["time"],
                    self.samples["cpu"],
                    self.samples["ram"],
                    self.samples["gpu_util"],
                    self.samples["gpu_mem"],
                    [emissions] * len(self.samples["time"]) # Replicate final value
                )
                writer.writerows(rows)
            print(f"[Profiler] Data saved to {filename}")

        # Plot
        if self.plot_output:
            self._plot_metrics(self.plot_output)

        if self.print_report:
            self._print_summary(duration, emissions)

    def _plot_metrics(self, filename):
        if not self.samples["time"]:
            return

        # --- Adaptive Sampling Fix ---
        # If we have too many points, downsample to avoid plotting a solid square
        MAX_PLOT_POINTS = 1000
        n_points = len(self.samples["time"])

        if n_points > MAX_PLOT_POINTS:
            step = n_points // MAX_PLOT_POINTS
            # Slice the arrays
            times = self.samples["time"][::step]
            cpu = self.samples["cpu"][::step]
            ram = self.samples["ram"][::step]
            gpu_u = self.samples["gpu_util"][::step]
            gpu_m = self.samples["gpu_mem"][::step]
        else:
            times = self.samples["time"]
            cpu = self.samples["cpu"]
            ram = self.samples["ram"]
            gpu_u = self.samples["gpu_util"]
            gpu_m = self.samples["gpu_mem"]

        fig, ax1 = plt.subplots(figsize=(10, 6))

        # CPU
        color_cpu = "#4c72b0"
        ax1.plot(times, cpu, label="CPU (%)", color=color_cpu, linewidth=1.5)
        ax1.fill_between(times, cpu, color=color_cpu, alpha=0.1)

        # GPU (on same axis as CPU since both are %)
        if self.monitor_gpu and max(gpu_u) > 0:
            color_gpu = "#55a868"
            ax1.plot(times, gpu_u, label="GPU (%)", color=color_gpu, linewidth=1.5)
            ax1.fill_between(times, gpu_u, color=color_gpu, alpha=0.1)

        ax1.set_xlabel("Time (s)", fontsize=10, fontweight='bold')
        ax1.set_ylabel("Load (%)", fontsize=10, fontweight='bold')
        ax1.set_ylim(bottom=0, top=105)
        ax1.tick_params(axis='y')

        # RAM (Twin Axis)
        ax2 = ax1.twinx()
        color_ram = "#c44e52"
        ax2.plot(times, ram, label="RAM (MB)", color=color_ram, linewidth=1.5, linestyle='--')
        ax2.set_ylabel("RAM (MB)", fontsize=10, fontweight='bold', color=color_ram)
        ax2.tick_params(axis='y', labelcolor=color_ram)

        # Combined Legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center",
                   bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=True)

        plt.title("System Resource Profile", fontweight='bold', y=1.1)
        plt.tight_layout()
        plt.savefig(filename, dpi=100)
        plt.close()
        print(f"[Profiler] Plot saved to {filename}")

    def _print_summary(self, duration, emissions):
        print("\n" + "="*40)
        print(f"       SYSTEM PROFILE REPORT")
        print("="*40)
        print(f"Duration:      {duration:.2f} s")
        print(f"Emissions:     {emissions:.6f} kg CO2eq")

        if self.samples["cpu"]:
            print(f"Avg CPU:       {np.mean(self.samples['cpu']):.1f}%")
            print(f"Max RAM:       {np.max(self.samples['ram']):.0f} MB")

        if self.monitor_gpu and self.samples["gpu_util"]:
            print(f"Avg GPU:       {np.mean(self.samples['gpu_util']):.1f}%")
            print(f"Max GPU Mem:   {np.max(self.samples['gpu_mem']):.0f} MB")
        print("="*40 + "\n")
