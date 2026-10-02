"""Privileged full-state diagnostic upper bound, not an ordinary policy."""

from __future__ import annotations

from dataclasses import asdict

from .schema import digest


class PrivilegedOracle:
    name = "privileged_full_state_oracle"

    def __init__(self):
        self.memo = {}
        self.nodes = 0

    def solve(self, env):
        state = env.snapshot()
        # Histories are sunk. Keep all transition-relevant state, rewards already paid,
        # remaining resources and the full private specification in the key.
        key_state = asdict(state)
        key_state["world"].pop("events")
        key_state["memory"].pop("tool_observations")
        key = digest({"instance": env.instance.specification_digest, "state": key_state})
        if key in self.memo:
            return self.memo[key]
        self.nodes += 1
        if not env.observe().action_mask:
            answer = (0.0, None)
        else:
            best, chosen = float("-inf"), None
            for action in env.observe().action_mask:  # PLAY wins exact/tolerance ties
                branch = env.clone()
                reward = branch.step(action).reward
                value = reward + self.solve(branch)[0]
                if value > best + 1e-9:
                    best, chosen = value, action
            answer = best, chosen
        self.memo[key] = answer
        return answer

    def choose(self, env):
        return self.solve(env)[1]


def exhaustive_value(env):
    """Unmemoized full legal schedule enumeration, solely for tiny verification cases."""
    if not env.observe().action_mask:
        return 0.0
    values = []
    for action in env.observe().action_mask:
        branch = env.clone()
        reward = branch.step(action).reward
        values.append(reward + exhaustive_value(branch))
    return max(values)
