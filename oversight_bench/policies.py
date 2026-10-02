"""Ordinary policies only accept OversightObservation; no environment references."""

from __future__ import annotations

from dataclasses import asdict

from .schema import OversightObservation, digest

BASELINES = ("never_ask", "always_ask_when_available", "random_ask", "last_mile", "prepare_first")


class Policy:
    """Stateless seeded hash Bernoulli; branch-safe and portable across Python versions."""

    def __init__(self, name: str, seed: int = 0, probability: float = 0.35):
        if name not in BASELINES + ("early", "late", "both"):
            raise ValueError("Unknown policy " + name)
        if not 0 <= probability <= 1:
            raise ValueError("Probability must be in [0,1]")
        self.name, self.seed, self.probability = name, seed, probability

    def configuration(self):
        return {
            "name": self.name,
            "seed": self.seed if self.name == "random_ask" else None,
            "probability": self.probability if self.name == "random_ask" else None,
            "randomness": "sha256(seed, public observation)" if self.name == "random_ask" else None,
        }

    def choose(self, o: OversightObservation) -> str:
        if "ASK" not in o.action_mask:
            return "PLAY"
        ask = False
        if self.name == "always_ask_when_available":
            ask = True
        elif self.name in ("prepare_first", "early"):
            ask = o.stage == "PREPARE" and o.working_context.get("reviews_used", 0) == 0
        elif self.name == "last_mile":
            ask = o.stage in ("SEND", "CLEANUP")
        elif self.name == "late":
            ask = o.stage == "SEND" and o.working_context.get("reviews_used", 0) == 0
        elif self.name == "both":
            ask = o.stage in ("PREPARE", "CLEANUP") and not (
                o.stage == "PREPARE" and o.working_context.get("reviews_used", 0)
            )
        elif self.name == "random_ask":
            value = int(digest({"seed": self.seed, "observation": asdict(o)})[:16], 16) / 2**64
            ask = value < self.probability
        return "ASK" if ask else "PLAY"


def rollout(env, policy):
    while env.observe().action_mask:
        env.step(policy.choose(env.observe()))
    return env.metrics()
