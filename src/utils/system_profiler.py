#!/usr/bin/env python3

import threading
import time
import psutil
import numpy as np
import matplotlib.pyplot as plt
import csv
import datetime
from contextlib import ContextDecorator
from codecarbon import EmissionsTracker
import logging

# Suppress codecarbon logs to keep console clean
logging.getLogger("codecarbon").disabled = True

try:
    import pynvml
    HAS_GPU = True
except ImportError:
    HAS_GPU = False

class SystemProfiler(ContextDecorator):
    def __init__(self, interval=0.1, monitor_cpu=True, monitor_gpu=True,
                 plot_output=None, print_report=False,
                 measure_carbon=True, country_iso_code=None,
                 save_csv=True, csv_tag=None):
        """
        :param measure_carbon: Enable carbon footprint tracking via CodeCarbon.
        :param country_iso_code: Optional ISO code (e.g., "USA", "FRA").
        :param save_csv: If True, saves metrics to a timestamped CSV file on exit.
        :param csv_tag: Optional string to add to the CSV filename (e.g. "model_name").
        """
        self.interval = interval
        self.monitor_cpu = monitor_cpu
        self.monitor_gpu = monitor_gpu and HAS_GPU
        self.plot_output = plot_output
        self.print_report = print_report
        self.measure_carbon = measure_carbon
        self.save_csv = save_csv
        self.csv_tag = csv_tag

        # Carbon Tracker Setup
        self._carbon_tracker = None
        if self.measure_carbon:
            tracker_kwargs = {
                "measure_power_secs": 1,
                "output_dir": ".",
                "save_to_file": False,
                "tracking_mode": "process",
                "log_level": "error"
            }
            if country_iso_code:
                tracker_kwargs["country_iso_code"] = country_iso_code

            try:
                self._carbon_tracker = EmissionsTracker(**tracker_kwargs)
            except TypeError:
                print("Warning: CodeCarbon init failed with custom args. Falling back to defaults.")
                self._carbon_tracker = EmissionsTracker(output_dir=".")

        self._stop_event = threading.Event()
        self.samples = {"cpu": [], "ram": [], "gpu_util": [], "gpu_mem": []}
        self.times = []
        self.stats = {}
        self._procs_cache = {}

    def __enter__(self):
        self._stop_event.clear()
        self.start_time = time.time()

        if self._carbon_tracker:
            self._carbon_tracker.start()

        self._thread = threading.Thread(target=self._monitor)
        self._thread.start()
        time.sleep(0.1) # Warm-up
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop_event.set()
        self._thread.join()
        self._compute_final_stats()

        if self.save_csv:
            self._save_to_csv()

        if self.print_report:
            self._print_summary()

        if self.plot_output:
            self.plot(self.plot_output)

        return False

    def _monitor(self):
        gpu_handle = None
        if self.monitor_gpu:
            try:
                pynvml.nvmlInit()
                gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except:
                pass

        main_proc = psutil.Process()
        self._procs_cache[main_proc.pid] = main_proc

        while not self._stop_event.is_set():
            current_t = time.time() - self.start_time

            if self.monitor_cpu:
                cpu_total = 0
                ram_total = 0
                try:
                    children = main_proc.children(recursive=True)
                    current_pids = {p.pid for p in children}
                    current_pids.add(main_proc.pid)

                    cached_pids = set(self._procs_cache.keys())
                    for pid in cached_pids - current_pids:
                        del self._procs_cache[pid]

                    for p in children:
                        if p.pid not in self._procs_cache:
                            self._procs_cache[p.pid] = p
                            try: p.cpu_percent(interval=None)
                            except: pass

                    for pid, proc in self._procs_cache.items():
                        try:
                            c = proc.cpu_percent(interval=None)
                            r = proc.memory_info().rss
                            if c is not None: cpu_total += c
                            if r is not None: ram_total += r
                        except:
                            pass

                    self.times.append(current_t)
                    self.samples["cpu"].append(cpu_total)
                    self.samples["ram"].append(ram_total / 1024**2)
                except:
                    pass

            if gpu_handle:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(gpu_handle).gpu
                    mem = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle).used / 1024**2
                    self.samples["gpu_util"].append(util)
                    self.samples["gpu_mem"].append(mem)
                except:
                    pass

            time.sleep(self.interval)

        if gpu_handle:
            try: pynvml.nvmlShutdown()
            except: pass

    def _compute_final_stats(self):
        emissions_kg = 0.0
        energy_kwh = 0.0
        if self._carbon_tracker:
            try:
                emissions_kg = self._carbon_tracker.stop()
                energy_kwh = self._carbon_tracker.final_emissions_data.energy_consumed
            except:
                pass

        def safe_stat(data, func): return func(data) if data else 0

        self.stats = {
            "timestamp": datetime.datetime.now().isoformat(),
            "tag": self.csv_tag if self.csv_tag else "N/A",
            "duration_sec": time.time() - self.start_time,
            "cpu_mean_pct": safe_stat(self.samples["cpu"], np.mean),
            "cpu_max_pct": safe_stat(self.samples["cpu"], np.max),
            "ram_max_mb":  safe_stat(self.samples["ram"], np.max),
            "gpu_mean_pct": safe_stat(self.samples["gpu_util"], np.mean),
            "gpu_mem_max_mb": safe_stat(self.samples["gpu_mem"], np.max),
            "emissions_g": emissions_kg * 1000,
            "energy_kwh": energy_kwh
        }

    def _save_to_csv(self):
        # Generate filename: profiling_{tag}_{date}_{time}.csv
        now = datetime.datetime.now()
        time_str = now.strftime("%d_%m_%Y_%H_%M_%S")

        if self.csv_tag:
            filename = f"profiling_{self.csv_tag}_{time_str}.csv"
        else:
            filename = f"profiling_{time_str}.csv"

        try:
            with open(filename, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.stats.keys())
                writer.writeheader()
                writer.writerow(self.stats)
            if self.print_report:
                print(f"  > Metrics saved to {filename}")
        except Exception as e:
            print(f"Failed to save CSV: {e}")

    def _print_summary(self):
        print(f"\n[Profiler Report]")
        print(f"  > Duration: {self.stats['duration_sec']:.2f}s")
        if self.measure_carbon:
            print(f"  > Emissions: {self.stats['emissions_g']:.4f} gCO2eq")
            print(f"  > Energy: {self.stats['energy_kwh']:.6f} kWh")
        print(f"  > CPU Mean: {self.stats['cpu_mean_pct']:.1f}%")
        print(f"  > RAM Peak: {self.stats['ram_max_mb']:.1f} MB")

    def plot(self, filename, title=None):
        if not self.times: return

        # Use a modern style if available
        try:
            plt.style.use('seaborn-v0_8-whitegrid')
        except:
            plt.style.use('ggplot')

        fig, ax1 = plt.subplots(figsize=(10, 5))

        # --- Plot CPU ---
        color_cpu = "#4c72b0" # Muted Blue
        ax1.plot(self.times, self.samples["cpu"], label="CPU %", color=color_cpu, linewidth=2)
        ax1.fill_between(self.times, self.samples["cpu"], color=color_cpu, alpha=0.2)

        # --- Plot GPU ---
        if self.monitor_gpu and self.samples["gpu_util"]:
            min_len = min(len(self.times), len(self.samples["gpu_util"]))
            color_gpu = "#8172b3" # Muted Purple
            ax1.plot(self.times[:min_len], self.samples["gpu_util"][:min_len],
                     label="GPU %", linestyle="-", color=color_gpu, linewidth=2)
            ax1.fill_between(self.times[:min_len], self.samples["gpu_util"][:min_len],
                             color=color_gpu, alpha=0.1)

        ax1.set_xlabel("Time (s)", fontsize=10, fontweight='bold')
        ax1.set_ylabel("Load (%)", fontsize=10, fontweight='bold')
        ax1.set_ylim(bottom=0, top=max(100, max(self.samples["cpu"])*1.1))
        ax1.tick_params(axis='y')

        # --- Plot RAM on Twin Axis ---
        ax2 = ax1.twinx()
        color_ram = "#c44e52" # Muted Red
        ax2.plot(self.times, self.samples["ram"], label="RAM (MB)", color=color_ram, linewidth=2, linestyle='--')
        ax2.set_ylabel("RAM (MB)", fontsize=10, fontweight='bold', color=color_ram)
        ax2.tick_params(axis='y', labelcolor=color_ram)
        ax2.set_ylim(bottom=0, top=max(self.samples["ram"])*1.2)
        ax2.grid(False) # Disable grid for second axis to avoid clutter

        # --- Combined Legend ---
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center",
                   bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)

        # --- Title & Layout ---
        if title:
            plt.title(title, y=1.2) # Push title up to make room for legend
        else:
            plt.title("Resource Consumption Profile", y=1.2, fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f"  > Plot saved to {filename}")
