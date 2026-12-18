"""Per-foot landing events sampled at the 50 Hz control boundary."""
import math

import torch


class TouchdownSpeed:
    def __init__(self, num_envs, num_feet, device, cfg, dt):
        self.start = float(cfg.touchdown_speed_start)
        self.cap = float(cfg.touchdown_speed_cap)
        if not 0 <= self.start < self.cap < math.inf or not math.isclose(dt, .02, rel_tol=1e-6):
            raise ValueError("Expected finite touchdown speed bounds and 50 Hz control")
        self.dt = dt
        shape = (num_envs, num_feet)
        self.supported = torch.zeros(shape, dtype=torch.bool, device=device)
        self.armed = torch.zeros_like(self.supported)
        self.was_loaded = torch.zeros_like(self.supported)
        self.unloaded_frames = torch.zeros(shape, dtype=torch.int32, device=device)
        self.previous_vz = torch.zeros(shape, device=device)
        self.candidate_vz = torch.zeros_like(self.previous_vz)
        self.event = torch.zeros_like(self.supported)
        self.cost = torch.zeros(num_envs, device=device)

    def reset(self, env_ids):
        for state in (self.supported, self.armed, self.was_loaded, self.unloaded_frames,
                      self.previous_vz, self.candidate_vz, self.event, self.cost):
            state[env_ids] = 0

    def update(self, fz, vz):
        """Use world Z force (N) and foot-centre velocity (m/s), once per action."""
        loaded = fz >= 5.
        confirmed = loaded & self.was_loaded
        self.event = self.armed & confirmed
        # The first confirmed support after reset is free. Require 60 ms
        # unloaded before counting another landing, even after a soft one.
        self.supported |= confirmed
        self.unloaded_frames = torch.where(self.supported & (fz <= 1.), self.unloaded_frames + 1, 0)
        lifted = self.unloaded_frames >= 3
        self.supported &= ~lifted
        self.armed = (self.armed | lifted) & ~confirmed

        # At confirmation t+1 use the velocity just before candidate t.
        # A one-frame tap cannot confirm and the next candidate replaces it.
        fraction = ((-self.candidate_vz - self.start) / (self.cap - self.start)).clamp(0., 1.)
        self.cost = (fraction.square() * self.event).sum(dim=1) / self.dt
        self.candidate_vz = torch.where(loaded, self.previous_vz, self.candidate_vz)
        self.previous_vz.copy_(vz)
        self.was_loaded = loaded
