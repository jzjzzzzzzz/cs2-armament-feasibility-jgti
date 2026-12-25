"""Private-equipment allocations from the study solver."""
import functools, itertools

@functools.lru_cache(200000)
def private_allocations(initial,kind,spec):
    # All costs are scoped minimum acquisition costs; no armor repair to100.
    if kind=='none':return ((0,0,0,0,0),)
    result=set()
    if kind=='armor_kit_counts':
        armor,kits=spec;na=max(0,armor-sum(p[0] for p in initial));nk=max(0,kits-sum(p[2] for p in initial))
        for a in itertools.combinations([i for i,p in enumerate(initial) if not p[0]],na):
            for k in itertools.combinations([i for i,p in enumerate(initial) if not p[2]],nk):result.add(tuple(650*(i in a)+400*(i in k) for i in range(5)))
    else:
        assert kind=='private_bundles' and len(spec)==5
        for assignment in set(itertools.permutations(spec)):
            costs=[]
            for current,target in zip(initial,assignment):
                newhelmet=bool(target[1] and not current[1])
                armor_needed=bool((target[0] or newhelmet) and not current[0])
                costs.append(650*armor_needed+350*newhelmet+400*bool(target[2] and not current[2]))
            result.add(tuple(costs))
    return tuple(sorted(result))
