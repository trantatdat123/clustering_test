from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Type

import torch


class DecayStrategy(ABC):
    @abstractmethod
    def compute(self, weight: float, delta_t: int) -> float:
        raise NotImplementedError


class ExponentialDecay(DecayStrategy):
    def __init__(self, rate: float = 0.01):
        self.rate = rate

    def compute(self, weight: float, delta_t: int) -> float:
        return weight * (2.0 ** (-self.rate * delta_t))


class DistanceStrategy(ABC):
    @abstractmethod
    def compute(self, x: torch.Tensor, y: torch.Tensor) -> float:
        raise NotImplementedError


class EuclideanDistance(DistanceStrategy):
    def compute(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return torch.dist(x, y, p=2).item()


class CosineDistance(DistanceStrategy):
    def compute(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return 1.0 - torch.nn.functional.cosine_similarity(
            x.unsqueeze(0), y.unsqueeze(0)
        ).item()


class ClusterObserver(ABC):
    @abstractmethod
    def on_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        raise NotImplementedError


class ClusterEventBus:
    def __init__(self):
        self._observers: List[ClusterObserver] = []

    def subscribe(self, observer: ClusterObserver) -> None:
        self._observers.append(observer)

    def emit(self, event_name: str, payload: Dict[str, Any]) -> None:
        for observer in self._observers:
            observer.on_event(event_name, payload)


class BaseClusterer(ABC):
    def __init__(self, event_bus: Optional[ClusterEventBus] = None):
        self.event_bus = event_bus or ClusterEventBus()

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        raise NotImplementedError


class OnlineClusterer(BaseClusterer):
    def __init__(
        self,
        distance_strategy: Optional[DistanceStrategy] = None,
        decay_strategy: Optional[DecayStrategy] = None,
        event_bus: Optional[ClusterEventBus] = None,
    ):
        super().__init__(event_bus)
        self.distance = distance_strategy or EuclideanDistance()
        self.decay = decay_strategy or ExponentialDecay()
        self.t = 0

    def process_point(self, x: torch.Tensor, **kwargs) -> int:
        self.t += 1
        candidates = self._find_candidates(x)
        cluster_id = self._assign_or_create(x, candidates, **kwargs)
        if self._should_maintain():
            self._maintain()
        return cluster_id

    @abstractmethod
    def _find_candidates(self, x: torch.Tensor) -> Any:
        raise NotImplementedError

    @abstractmethod
    def _assign_or_create(self, x: torch.Tensor, candidates: Any, **kwargs) -> int:
        raise NotImplementedError

    def _should_maintain(self) -> bool:
        return False

    def _maintain(self) -> None:
        pass

    @abstractmethod
    def predict(self, x: torch.Tensor) -> int:
        raise NotImplementedError


class GibbsClusterer(BaseClusterer):
    def fit(self, data: Any, n_iters: int = 50, **kwargs) -> Any:
        self._initialize_state(data, **kwargs)
        for iteration in range(n_iters):
            self._gibbs_step(data, **kwargs)
            self.event_bus.emit("gibbs_iteration", {"iteration": iteration})
        return self._extract_assignments()

    @abstractmethod
    def _initialize_state(self, data: Any, **kwargs) -> None:
        raise NotImplementedError

    @abstractmethod
    def _gibbs_step(self, data: Any, **kwargs) -> None:
        raise NotImplementedError

    @abstractmethod
    def _extract_assignments(self) -> Any:
        raise NotImplementedError


class ClustererFactory:
    _registry: Dict[str, Type[BaseClusterer]] = {}

    @classmethod
    def register(cls, *names: str) -> Callable[[Type[BaseClusterer]], Type[BaseClusterer]]:
        if not names:
            raise ValueError("ClustererFactory.register requires at least one name.")

        def decorator(subclass: Type[BaseClusterer]) -> Type[BaseClusterer]:
            for name in names:
                cls._registry[name.lower()] = subclass
            return subclass

        return decorator

    @classmethod
    def available(cls) -> List[str]:
        return sorted(cls._registry.keys())

    @classmethod
    def create(cls, name: str, **kwargs) -> BaseClusterer:
        key = name.lower()
        if key not in cls._registry:
            raise ValueError(
                f"Unknown clusterer: {name}. Available: {list(cls._registry.keys())}"
            )
        return cls._registry[key](**kwargs)


@dataclass
class MicroCluster:
    center: torch.Tensor
    weight: float
    last_updated: int
