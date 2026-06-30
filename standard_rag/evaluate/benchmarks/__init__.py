"""benchmark 适配器。"""

from standard_rag.evaluate.benchmarks.base import BenchmarkDataset, BenchmarkSample
from standard_rag.evaluate.benchmarks.beir import BeirAdapter
from standard_rag.evaluate.benchmarks.beir_scifact import BeirScifactBenchmark
from standard_rag.evaluate.benchmarks.custom import CustomBenchmark
from standard_rag.evaluate.benchmarks.dureader import DuReaderBenchmark
from standard_rag.evaluate.benchmarks.dureader_5k import DuReader5kBenchmark
from standard_rag.evaluate.benchmarks.mini import MiniBenchmark
from standard_rag.evaluate.benchmarks.mteb_zh import MtebZhBenchmark
from standard_rag.evaluate.benchmarks.registry import build_benchmark

__all__ = [
    "BenchmarkDataset",
    "BenchmarkSample",
    "MiniBenchmark",
    "BeirAdapter",
    "BeirScifactBenchmark",
    "CustomBenchmark",
    "MtebZhBenchmark",
    "DuReaderBenchmark",
    "DuReader5kBenchmark",
    "build_benchmark",
]
