"""Thermal monitoring during tests on the local GTX 1650."""

import ctypes
import threading
import time


class Memory(ctypes.Structure):
    _fields_ = [(key, ctypes.c_ulonglong) for key in ("total", "free", "used")]


class Monitor:
    def __init__(self, proc):
        self.proc = proc
        self.stop = threading.Event()
        self.samples = []
        self.energy = []
        self.tripped = False
        self.nvml = ctypes.CDLL("nvml.dll")
        self.gpu = ctypes.c_void_p()
        if self.nvml.nvmlInit_v2() or self.nvml.nvmlDeviceGetHandleByIndex_v2(
            0, ctypes.byref(self.gpu)
        ):
            raise RuntimeError("NVML init failed")
        self.start = time.monotonic()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def poll(self):
        start = self.start
        while not self.stop.is_set():
            temp, clock = ctypes.c_uint(), ctypes.c_uint()
            err = self.nvml.nvmlDeviceGetTemperature(self.gpu, 0, ctypes.byref(temp))
            self.nvml.nvmlDeviceGetClockInfo(self.gpu, 0, ctypes.byref(clock))
            self.samples.append(
                [round(time.monotonic() - start, 2), temp.value, clock.value]
            )
            mw, mem = ctypes.c_uint(), Memory()
            power_err = self.nvml.nvmlDeviceGetPowerUsage(self.gpu, ctypes.byref(mw))
            mem_err = self.nvml.nvmlDeviceGetMemoryInfo(self.gpu, ctypes.byref(mem))
            self.energy.append(
                [
                    time.monotonic() - start,
                    None if power_err else mw.value / 1000,
                    None if mem_err else mem.used / 1048576,
                ]
            )
            if err or temp.value >= 84:
                self.tripped = True
                self.proc.terminate()
                return
            self.stop.wait(0.5)

    def close(self):
        self.stop.set()
        self.thread.join()
        self.nvml.nvmlShutdown()
