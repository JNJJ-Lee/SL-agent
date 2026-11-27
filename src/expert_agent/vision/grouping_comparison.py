"""Offline controlled proposal experiments on fixed observations; never ABC.

Resource widths limit search, not physical angles/distances. Training references
are accepted by target-building helpers only; proposal/inference APIs are blind.
"""
from itertools import combinations
from copy import deepcopy
import warnings

import numpy as np

from . import grouping_learning as base


def append_alternatives(previous, additions, member_key):
    """A stable old-priority queue plus new alternatives; no labels or cuts.

    Scores are retained but are not globally sorted across the two tiers.
    This restores preservation across both generation stages.
    """
    def key(row):
        members=row[member_key]
        return tuple(sorted(tuple(sorted(g)) for g in members)) if member_key=='images' else tuple(sorted(members))
    seen=set();result=[]
    for tier,rows in (('baseline_priority',previous),('branch_fallback',additions)):
        for row in rows:
            identifier=key(row)
            if identifier in seen:continue
            seen.add(identifier)
            result.append(dict(deepcopy(row),source_tier=tier))
    return result


def _transform(x, median, scale):
    x = np.asarray(x, float)
    missing = ~np.isfinite(x)
    z = np.tanh((np.where(missing, median, x) - median) / scale)
    products = [z[:, i] * z[:, j] for i in range(x.shape[1]) for j in range(i, x.shape[1])]
    return np.column_stack([z, *products, missing.astype(float)])


def fit_interaction(rows, reg):
    x = np.asarray([r['x'] for r in rows], float)
    median = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
    scale = np.where(np.isfinite(x), x, median).std(axis=0)
    scale[scale == 0] = 1.
    return dict(family='bounded_quadratic_interaction', transform_median=median.tolist(),
                transform_scale=scale.tolist(),
                base=base.fit(_transform(x, median, scale), [r['y'] for r in rows],
                              [r['group'] for r in rows], reg))


def predict_relation(model, x):
    if model.get('family') == 'bounded_quadratic_interaction':
        return base.predict(model['base'], _transform(x, model['transform_median'], model['transform_scale']))
    return base.predict(model, x)


def choose_interaction(rows):
    groups = np.array([r['group'] for r in rows])
    y = np.array([r['y'] for r in rows])
    folds = base.fold_map(list(groups), 3)
    selection = []
    for reg in (.0001, .001, .01, .1):
        scores = np.zeros(len(rows))
        for fold in sorted(set(folds.values())):
            ids = [i for i, r in enumerate(rows) if folds[r['group']] == fold]
            train = [r for r in rows if folds[r['group']] != fold]
            scores[ids] = predict_relation(fit_interaction(train, reg), [rows[i]['x'] for i in ids]) if train else np.mean(y)
        cut = base.best_cut(y, scores)
        m = base.metrics(y, scores, cut)
        selection.append(dict(reg=reg, cut=cut, quality=m['balanced_accuracy'] or m['accuracy']))
    choice = max(selection, key=lambda r: (r['quality'], r['reg']))
    return dict(model=fit_interaction(rows, choice['reg']), cut=choice['cut'], selection=selection,
                training_groups=sorted(set(groups)), examples=len(rows))


def branch_propose(ids, pair_scores, cut, *, width, supports=None):
    """Keep distinct local growth routes for each anchor, and the old pool.

    Mean/minimum scores and the training-selected cut are unchanged. Singleton
    and legacy alternatives survive. Each anchor retains at most width states
    per size and per criterion. No powerset enumeration and no labels here.
    """
    if width < 1:
        raise ValueError('Positive search budget required')
    ids = sorted(ids)
    legacy = base.propose(ids, pair_scores, cut, supports=supports)
    pool = set(legacy['candidates'])
    support = {i: set(supports[i]) if supports is not None else {i} for i in ids}
    memo = {}

    def statistics(group):
        if group not in memo:
            values = [pair_scores.get((a,b), 0.) for a,b in combinations(group, 2)]
            memo[group] = (float(np.mean(values)), float(min(values))) if values else (1., 1.)
        return memo[group]

    for criterion in (0, 1):
        frontier = {i: [(i,)] for i in ids}
        while any(frontier.values()):
            next_frontier = {}
            for anchor, states in frontier.items():
                possibilities = {}
                for state in states:
                    used = set().union(*(support[i] for i in state))
                    for item in ids:
                        if item in state or used & support[item]:
                            continue
                        union = tuple(sorted((*state, item)))
                        score = statistics(union)[criterion]
                        if score >= cut:
                            possibilities[union] = score
                chosen = sorted(possibilities, key=lambda g: (-possibilities[g], g))[:width]
                next_frontier[anchor] = chosen
                pool.update(chosen)
            frontier = next_frontier
    return dict(candidates=sorted(pool, key=lambda g: (len(g), g)), partitions=legacy['partitions'],
                method='legacy_plus_anchored_bounded_branches', width=width)


def whole_group_target(members, reference):
    members = set(members)
    if members & set(reference.get('needs_split_atoms', [])):
        return None
    assigned = {a:g['id'] for g in reference['fragments']['image_groups'] for a in g['atoms']}
    unknown = set(reference['fragments']['unknown_atoms']) | set(reference['fragments']['excluded_atoms'])
    if members <= set(assigned):
        return int(len({assigned[a] for a in members}) == 1)
    if members & set(assigned) and members & unknown:
        return 0
    return None


def whole_group_features(members, context, nodes, pairs, pair_scores):
    members = sorted(members)
    mask = np.logical_or.reduce([context['masks'][a] for a in members])
    exact = base.describe_atom(mask, context['arrays'], context['center'], context['psf'])
    vectors = np.array([pairs[a,b] for a,b in combinations(members, 2)], float)
    links = [pair_scores[a,b] for a,b in combinations(members, 2)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        stats = np.r_[np.nanmean(vectors, axis=0), np.nanmin(vectors, axis=0), np.nanmax(vectors, axis=0)] if len(vectors) else np.full(42, np.nan)
    return np.r_[len(members), exact, stats, np.mean(links) if links else np.nan,
                 min(links) if links else np.nan, max(links) if links else np.nan]


def score_images(pool, pair_scores, relevance, whole_model=None, whole_features=None):
    """A queue of alternatives, not a single mandatory partition.

    Base queue uses the average model link for groups, relevance for singletons.
    Learned whole-group scores change only this queue, never pool membership.
    """
    values = [np.mean([pair_scores[a,b] for a,b in combinations(g,2)]) if len(g)>1 else relevance[g[0]] for g in pool]
    queue = [dict(atoms=list(g), score=float(s)) for g,s in sorted(zip(pool, values), key=lambda p: (-p[1], p[0]))]
    if whole_model is None:
        return queue
    slots = [i for i,r in enumerate(queue) if len(r['atoms'])>1]
    groups = [tuple(queue[i]['atoms']) for i in slots]
    scores = base.predict(whole_model, np.array([whole_features[g] for g in groups])) if groups else []
    ordered = sorted(zip(groups, scores), key=lambda p: (-p[1], p[0]))
    for i,(g,s) in zip(slots, ordered):
        queue[i] = dict(atoms=list(g), score=float(s), queue_scope='whole-group score within non-singleton slots')
    return queue


def system_candidates(image_pool, nodes, pairs, context, models, *, width=0, image_cache=None):
    """Reuse the frozen runtime ranker; vary only relation family/search.

    All image alternatives participate. Original atoms cannot occur twice in a
    system. Exact union pixels are used for image descriptors, never gap fill.
    """
    image_cache = {} if image_cache is None else image_cache
    images = {f'G{i+1}':tuple(g) for i,g in enumerate(image_pool)}
    features = {}; centroids = {}; masks = {}
    for uid, members in images.items():
        if members not in image_cache:
            mask = np.logical_or.reduce([context['masks'][a] for a in members])
            image_cache[members] = (mask, base.describe_atom(mask, context['arrays'], context['center'], context['psf']),
                                    np.argwhere(mask)[:,::-1].mean(axis=0)/context['psf'])
        masks[uid], features[uid], centroids[uid] = image_cache[members]
    keys = [(a,b) for a,b in combinations(sorted(images),2) if not set(images[a]) & set(images[b])]
    vectors = []
    for a,b in keys:
        closest = min(pairs[tuple(sorted((i,j)))][0] for i in images[a] for j in images[b])
        vectors.append(base.describe_pair(masks[a], masks[b], features[a], features[b], context['center'],
                       context['psf'], dict(minimum_pixel_center_distance_psf=closest, endpoint_pairs=[]))[:8])
    relation = models['system_pairs']
    probabilities = predict_relation(relation['model'], vectors) if vectors else []
    scores = {p:float(v) for p,v in zip(keys, probabilities)}
    if width:
        proposals = branch_propose(list(images), scores, relation['cut'], width=width, supports=images)['candidates']
    else:
        proposals = base.propose(list(images), scores, relation['cut'], supports=images)['candidates']
    proposed = set(proposals) | {k for k,v in scores.items() if v >= relation['cut']}
    proposed = sorted(proposed)
    observed = {a:float(s) for a,s in zip(sorted(nodes), base.predict(models['relevance']['model'], [nodes[a] for a in sorted(nodes)]))}
    pair_keys = sorted(pairs)
    fragment_values = predict_relation(models['fragments']['model'], [pairs[k] for k in pair_keys]) if pair_keys else []
    fragment_scores = {k:float(s) for k,s in zip(pair_keys, fragment_values)}
    x = [np.r_[base.set_features(g, features, centroids), base.ranking_statistics([images[i] for i in g], observed, fragment_scores)] for g in proposed]
    ranks = base.predict(models['system_sets']['model'], x) if x else []
    result = [dict(images=[list(g) for g in sorted(images[i] for i in group)], ranking_score=float(score)) for group,score in zip(proposed, ranks)]
    return sorted(result, key=lambda r: (-r['ranking_score'], r['images']))
