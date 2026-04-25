import functools
from time import time
from abc import ABC, abstractmethod
from concurrent.futures.thread import ThreadPoolExecutor
from typing import List, Callable, Iterator

from numpy.random import shuffle


class Dependency:
    def __init__(self, rdd: "MiniRDD"):
        self.rdd = rdd


class NarrowDependency(Dependency):
    pass


class ShuffleDependency(Dependency):
    def __init__(self, rdd: "MiniRDD", partitioner: "Partitioner"):
        super().__init__(rdd)
        self.partitioner = partitioner


class Partitioner(ABC):
    def __init__(self, num_partitions: int):
        self.num_partitions = num_partitions

    @abstractmethod
    def get_partition(self, key):
        """
        Given key, calculate which partition should
        the item be assigned to.
        :param key: A key of an item in arbitrary type.
        :return: The integer that decides the partition.
        """

class HashPartitioner(Partitioner):
    def get_partition(self, key):
        return hash(key) % self.num_partitions


class TaskContext:
    def __init__(self, task_id: int):
        self.task_id = task_id
        self._map_stage = None
        self._map_stages = []


class MiniRDD:
    def __init__(self, context, dependencies: List[Dependency]):
        self.context = context
        self.dependencies = dependencies
        self.partitions = []
        self._id = context.next_rdd_id()

        # TODO: Do cache for later reuse.
        self.cache = None

    def map(self, f: Callable) -> "MiniRDD":
        """
        Extend current RDD to a `map` transformation, which
        returns a new distributed dataset formed by
        passing each element of the source through
        the function `f`.
        :param f: Map function.
        :return: A Map RDD that takes dependency of
            the current RDD.
        """
        return MapRDD(self.context, [NarrowDependency(self)], f)

    def flat_map(self, f: Callable) -> "MiniRDD":
        """
        Extend current RDD to a `flat_map` transformation, which
        returns multiple items based on a single input item
        and collect into a single dimensional array.
        :param f: Flat map function. Must be one-to-many.
        :return: A FlatMap RDD that takes dependency of
            the current RDD.
        """
        return FlatMapRDD(self.context, [NarrowDependency(self)], f)

    def filter(self, f: Callable) -> "MiniRDD":
        """
        Extend current RDD to a `filter` transformation, which
        return a new dataset formed by selecting those
        elements of the source on which func returns true
        :param f: Filter function.
        :return: A Filter RDD that takes dependency of
            the current RDD.
        """
        return FilterRDD(self.context, [NarrowDependency(self)], f)

    def distinct(self, num_partitions=2) -> "MiniRDD":
        """
        Extend current RDD to a `distinct` transformation, which
        return a new dataset that contains the distinct elements
        of the source.
        :param f: Distinct function.
        :return: A Distinct RDD that takes dependency of
            the current RDD.
        """

        keyed = self.map(lambda x: (x, None))
        partitioner = HashPartitioner(num_partitions)
        dep = ShuffleDependency(keyed, partitioner)
        return DistinctRDD(self.context, [dep])

    def reduce_by_key(self, func: Callable, num_partitions=2) -> "MiniRDD":
        """
        Extend the current RDD to a `reduce_by_key` transformation,
        which specifies a transitive function `(value, value) => value`
        that summarizes multiple values of the same key.

        This leads to a shuffle dependency.

        :param func: The transitive many-to-one function.
        :param num_partitions: The number of partitions.
        :return: A Shuffle RDD that takes dependency of
            the current RDD.
        """
        partitioner = HashPartitioner(num_partitions)
        dep = ShuffleDependency(self, partitioner)
        return ReduceByKeyRdd(self.context, [dep], func)

    def join(self, other: "MiniRDD", num_partitions=2) -> "MiniRDD":
        """
        Extend the current RDD to a `join` transformation,
        which specifies a transitive function `[(key, value)] => (key, [value])`
        that summarizes multiple values of the same key.
        :param other: The other RDD to be joined.
        :param num_partitions: The number of partitions.
        :return: A CoGroupedRDD that takes dependency of
            the current RDD.
        """
        partitioner = HashPartitioner(num_partitions)
        dep1 = ShuffleDependency(self, partitioner)
        dep2 = ShuffleDependency(other, partitioner)
        return CoGroupedRDD(self.context, [dep1, dep2]).flat_map(self._join_flat)

    def _join_flat(self, item):
        k, (vs1, vs2) = item
        return [(k, (v1, v2)) for v1 in vs1 for v2 in vs2]

    def collect(self) -> List:
        """
        Fires a collection action when called.
        Returns all the results from the current RDD.
        :return: All the results of the current RDD.
        """
        return self.context.run_job(self, lambda it: list(it))

    def count(self) -> int:
        """
        Fires a count action when called.
        Returns the number of elements in the current RDD.
        :return: The number of elements in the current RDD.
        """

        # Get a list from each partition, and sum the length of the lists.
        return sum(self.context.run_job(self, lambda it: [len(list(it))]))

    def first(self):
        """
        Fires an action, returns the first element of this RDD.
        :return: The first element.
        """
        results = self.collect()
        return results[0] if len(results) > 0 else None

    def take(self, n: int):
        """
        Take the first n elements from this RDD.
        If n is larger than this RDD's data number,
        return the entire RDD's data.
        :param n: The number of elements to take.
        :return: The selected portion of RDD's data.
        """
        results = self.collect()
        if not results:
            return []
        return results[:n]

    def compute(self, split: int, ctx: TaskContext) -> Iterator:
        """
        Fires a computation action when called.
        :param split: Which partition.
        :param ctx: Task context.
        :return: The defined computation result.
        """
        raise NotImplementedError


class ParallelCollectionRDD(MiniRDD):
    def __init__(self, context, data: List, num_slices=1):
        """
        Initialization node of the linage.
        :param context: Task context.
        :param data: Data to be parallelized.
        :param num_slices: Number of partitions.
        """
        super().__init__(context, [])
        self.data = data
        self.num_slices = num_slices
        self.partitions = self._split()

    def _split(self):
        """
        Defines which data are input into which partition.
        :return: A nested list, each element is a list,
            which corresponds to a partition.
        """
        step = max(1, len(self.data) // self.num_slices)
        return [self.data[i:i + step] for i in range(0, len(self.data), step)]

    def compute(self, split: int, ctx: TaskContext):
        """
        Fires a split version of the original dataset
        when called.
        :param split: Which partition.
        :param ctx: Task context.
        :return: The list corresponding to this partition.
        """
        return iter(self.partitions[split])


class MapRDD(MiniRDD):
    def __init__(self, context, deps, func: Callable = lambda x: x):
        super().__init__(context, deps)
        self.func = func
        self.prev = deps[0].rdd
        self.partitions = self.prev.partitions

    def compute(self, split: int, ctx: TaskContext):
        """
        Fires a `mapped` version of the original dataset
        when called.
        :param split: Which partition.
        :param ctx: Task context.
        :return: The mapped version of the input dataset.
        """
        return (self.func(x) for x in self.prev.compute(split, ctx))


class FlatMapRDD(MapRDD):
    def compute(self, split: int, ctx: TaskContext):
        """
        Fires a `flat-mapped` version of the original dataset
        when called.
        :param split: Which partition.
        :param ctx: Task context.
        :return: The mapped version of the input dataset.
        """
        res = []
        for x in self.prev.compute(split, ctx):
            res.extend(self.func(x))
        return iter(res)


class FilterRDD(MapRDD):
    def compute(self, split: int, ctx: TaskContext):
        """
        Fires a `filtered` version of the original dataset
        when called.
        :param split: Which partition.
        :param ctx: Task context.
        :return: The mapped version of the input dataset.
        """
        return (x for x in self.prev.compute(split, ctx) if self.func(x))


class ShuffledRDD(MiniRDD):
    def __init__(self, ctx, deps):
        super().__init__(ctx, deps)
        self.dep = deps[0]
        self.partitioner = self.dep.partitioner
        self.partitions = list(range(self.partitioner.num_partitions))

    def _out(self, data: list):
        raise NotImplementedError

    def compute(self, split: int, ctx: TaskContext):
        data = []
        for m in ctx._map_stage.map_outputs.values():
            for pid, d in m:
                if pid == split:
                    data.extend(d)
        return self._out(data)


class ReduceByKeyRdd(ShuffledRDD):
    def __init__(self, ctx, deps, func):
        super().__init__(ctx, deps)
        self.func = func

    def _out(self, data: list):
        grouped = {}
        for k, v in data:
            grouped.setdefault(k, []).append(v)
        return iter((k, functools.reduce(self.func, vs)) for k, vs in grouped.items())


class DistinctRDD(ShuffledRDD):
    def __init__(self, ctx, deps):
        super().__init__(ctx, deps)

    def _out(self, data: list):
        seen = set()
        result = []
        for item in data:
            if item not in seen:
                seen.add(item)
                result.append(item)
        return (k for k, _ in result)


class CoGroupedRDD(MiniRDD):
    def __init__(self, ctx, deps):
        super().__init__(ctx, deps)
        self.partitioner = deps[0].partitioner
        self.partitions = list(range(self.partitioner.num_partitions))

    def compute(self, split: int, ctx: TaskContext):
        s1, s2 = ctx._map_stages
        d1 = self._fetch(split, s1)
        d2 = self._fetch(split, s2)
        g1, g2 = {}, {}
        for k, v in d1: g1.setdefault(k, []).append(v)
        for k, v in d2: g2.setdefault(k, []).append(v)
        all_k = set(g1) | set(g2)
        return iter((k, (g1.get(k, []), g2.get(k, []))) for k in all_k)

    def _fetch(self, split, stage):
        res = []
        for m in stage.map_outputs.values():
            for pid, d in m:
                if pid == split:
                    res.extend(d)
        return res


class ShuffleMapStage:
    """
    Intermediate stage of a wide dependency.
    Stores the results of this wide dependency.
    """
    def __init__(self, rdd, dep):
        self.rdd = rdd
        self.shuffle_dep = dep
        self.num_partitions = len(rdd.partitions)
        self.map_outputs = {}


class ResultStage:
    """

    """
    def __init__(self, rdd):
        self.rdd = rdd
        self.num_partitions = len(rdd.partitions)


class DAGScheduler:
    def __init__(self, ctx):
        self.ctx = ctx
        self.task_id = 0

    def run_job(self, rdd: MiniRDD, func):

        # Recursively trace, find all ShuffleDependency
        shuffle_deps = self._find_all_shuffle_deps(rdd)

        # Create ShuffleMapStage according to the order
        # of the found ShuffleDependency
        shuffle_stages = [ShuffleMapStage(dep.rdd, dep) for dep in shuffle_deps]

        # Run all the ShuffleMapStorage
        for s in shuffle_stages:
            self._run_shuffle_map(s)

        # Run ResultStorage
        res_stage = ResultStage(rdd)
        return self._run_result(res_stage, func, shuffle_stages)

    def _find_all_shuffle_deps(self, rdd: MiniRDD) -> List[ShuffleDependency]:
        """
        Recurse on the entire lineage, find all the ShuffleDependency.
        The discovered ShuffleDependency is automatically placed
        from start to end by recursion.
        :param rdd: The RDD where the recursive search starts.
        """
        deps = []
        for dep in rdd.dependencies:
            if isinstance(dep, ShuffleDependency):
                deps.append(dep)
            else:
                # Pass through narrow dependency
                deps.extend(self._find_all_shuffle_deps(dep.rdd))
        return deps

    def _run_shuffle_map(self, stage):
        """
        Run all the ShuffleDependency from start to end.
        :param stage:
        :return:
        """
        with ThreadPoolExecutor(16) as pool:
            tasks = [pool.submit(self._map_task, stage.rdd, i, stage.shuffle_dep)
                     for i in range(stage.num_partitions)]
            for i, t in enumerate(tasks):
                stage.map_outputs[i] = t.result()

    def _map_task(self, rdd, split, dep):
        """
        Starting from the shuffle dependency's parent RDD, trace back through
        the narrow dependency chain using recursive compute() calls, then
        partition the results according to the shuffle partitioner.

        The narrow dependencies are executed lazily and sequentially within
        this task when rdd.compute() is called.

        :param rdd: The RDD before shuffle (may have narrow dependency parents).
        :param split: Which partition of this RDD to compute.
        :param dep: The shuffle dependency that defines partitioning.
        :return: List of (partition_id, data) tuples for shuffled partitions.
        """
        it = rdd.compute(split, TaskContext(self.task_id))
        self.task_id += 1
        parts = [[] for _ in range(dep.partitioner.num_partitions)]
        for k, v in it:
            parts[dep.partitioner.get_partition(k)].append((k, v))
        return [(i, p) for i, p in enumerate(parts) if p]

    def _run_result(self, stage, func, shuffle_stages):
        """
        Run all the narrow dependencies after all the wide dependencies
        are run.
        :param stage:
        :param func:
        :param shuffle_stages:
        :return:
        """
        with ThreadPoolExecutor(16) as pool:
            results = []
            for i in range(stage.num_partitions):
                ctx = TaskContext(self.task_id)
                self.task_id += 1

                if len(shuffle_stages) == 1:
                    ctx._map_stage = shuffle_stages[0]
                elif len(shuffle_stages) >= 2:
                    ctx._map_stages = shuffle_stages[:2]

                f = pool.submit(lambda: func(stage.rdd.compute(i, ctx)))
                results.extend(f.result())

            return results


class HAVIContext:
    def __init__(self):
        self.rdd_id = 0
        self.scheduler = DAGScheduler(self)

    def next_rdd_id(self):
        self.rdd_id += 1
        return self.rdd_id - 1

    def parallelize(self, data, num_slices=2):
        return ParallelCollectionRDD(self, data, num_slices)

    def run_job(self, rdd, func):
        return self.scheduler.run_job(rdd, func)


if __name__ == "__main__":
    ctx = HAVIContext()

    # Test 1: Word Count

    time_start = time()
    word_map = {"Hello":1e7 + 1145, "world":1e7 + 1419, "spark":1e7 + 810, "cloud":1e7 + 980, "computing": 1e7 + 996}

    _text = []

    for k, v in word_map.items():
        _text.extend([k] * int(v))

    shuffle(_text)

    text1 = " ".join(_text)

    rdd = (ctx.parallelize(text1.split(), 32)
           .map(lambda w: (w, 1))
           .reduce_by_key(lambda a, b: a + b))

    result = rdd.collect()

    duration = time() - time_start
    print("Duration: %.2f" % duration)
    print(result)

    distinct_words = ctx.parallelize(text1.split(), 32).distinct().count()
    print(distinct_words)