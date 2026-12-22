import math
import random


def rng_for_key(aliases: frozenset[str], seed: int) -> random.Random:
    key = f"{seed}|{','.join(sorted(aliases))}"
    return random.Random(key)


def get_noisy_cards(
        correct_cards: dict[frozenset[str], int],
        m_0: float = 1.0,  # median at d=0
        r: float = 0.45,  # per-join median decay (e.g. 0.85 -> -15% per join)
        seed: int = 42,
        sigma_0: float = 1.1,
        gamma: float = 10,
) -> dict[frozenset[str], int]:
    mu_0 = math.log(m_0)
    beta = math.log(r)
    noisy_cards: dict[frozenset[str], int] = {}

    for aliases, true_card in correct_cards.items():
        k = len(aliases)
        d = k - 1

        mu_d = mu_0 + beta * d
        sigma_d = sigma_0 + gamma * d

        error_factor: float = rng_for_key(aliases, seed).lognormvariate(mu_d, sigma_d)
        noisy_cards[aliases] = max(1, int(true_card * error_factor))

    return noisy_cards

