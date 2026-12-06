"""Training and portable NPZ checkpoints for scalar Softplus implicit fields."""
import json
import time


def check_inference(params, beta):
    """Check compiled and single-point inference against a small NumPy reference."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    xs = np.random.default_rng(123).uniform(-1., 1., (16, params[0][0].shape[0])).astype(np.float32)
    reference = xs
    for w, b in params[:-1]:
        reference = np.logaddexp(0., beta*(reference@np.asarray(w)+np.asarray(b)))/beta
    reference = reference@np.asarray(params[-1][0])+np.asarray(params[-1][1])
    predictions = jax.jit(lambda x: network(params, x, beta))(jnp.asarray(xs))
    dynamic = jax.jit(network, static_argnums=2)(params, jnp.asarray(xs), beta)
    point_fn = jax.jit(lambda x: network(params, x, beta))
    single = jnp.stack([point_fn(jnp.asarray(x)) for x in xs])
    for result in (predictions, dynamic, single):
        np.testing.assert_allclose(result, reference, atol=2e-5, rtol=2e-5,
            err_msg='Compiled MLP inference disagrees with the NumPy reference')
    return max(float(np.max(np.abs(np.asarray(result)-reference)))
               for result in (predictions, dynamic, single))


def network(params, x, beta=10.):
    import jax
    for weight, bias in params[:-1]:
        # Scale both affine terms explicitly: XLA 0.11 GPU GEMM rewriting
        # can turn beta*(x@weight+bias) into beta*(x@weight)+bias.
        x = jax.nn.softplus(x @ (beta * weight) + beta * bias) / beta
    return x @ params[-1][0] + params[-1][1]


def load_field(checkpoint, scale=1.):
    """Restore the scalar Softplus field as scale * f(x / scale)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    jax.config.update('jax_default_matmul_precision', 'highest')
    with np.load(checkpoint, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
        weights = tuple((jnp.asarray(data[f'w{i}']), jnp.asarray(data[f'b{i}']))
                        for i in range(metadata['depth']+1))
    check_inference(weights, metadata['beta'])
    # Absorb the Softplus scale into affine weights. This is algebraically
    # identical but avoids scalar interval broadcasts between bound layers.
    beta = metadata['beta']
    affine = tuple((w*(beta/scale) if i == 0 else w*(scale/beta) if i == len(weights)-1 else w,
                    b*beta if i < len(weights)-1 else b*scale)
                   for i, (w, b) in enumerate(weights))
    def field(_params, x):
        for w, b in affine[:-1]:
            x = jax.nn.softplus(x @ w + b)
        return x @ affine[-1][0] + affine[-1][1]
    return field


def train(dim, args, sample_batch, *, occupancy=False):
    import jax
    import jax.numpy as jnp
    import optax
    widths = [dim] + [args.hidden]*args.depth + [1]
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.depth+2)
    params = tuple((jax.nn.initializers.glorot_uniform()(keys[i], (a, b)), jnp.zeros(b))
                   for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])))
    optimizer = optax.adam(optax.cosine_decay_schedule(args.lr, args.steps, alpha=0.1))
    state = optimizer.init(params)

    def loss_fn(p, xs, ys):
        values = network(p, xs, args.beta)[..., 0]
        if occupancy:
            # Negative field values denote solid, consistent with the SDF fits.
            return jnp.mean(optax.sigmoid_binary_cross_entropy(-values, ys))
        error = values - ys
        # Preserve the global field while giving the zero set more influence.
        weights = 1. + 9.*jnp.exp(-(ys/0.06)**2)
        return jnp.mean(weights*error**2) / jnp.mean(weights)

    @jax.jit
    def step(p, opt_state, key):
        key, subkey = jax.random.split(key)
        xs, ys = sample_batch(subkey)
        loss, grads = jax.value_and_grad(loss_fn)(p, xs, ys)
        updates, opt_state = optimizer.update(grads, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, key, loss

    key = keys[-1]
    started = time.perf_counter()
    loss_name = 'binary cross-entropy' if occupancy else 'weighted MSE'
    for i in range(args.steps):
        params, state, key, loss = step(params, state, key)
        if i % max(1, args.steps//20) == 0 or i == args.steps-1:
            print(f'Step {i+1}/{args.steps}: {loss_name} {float(loss):.7g}', flush=True)
    jax.block_until_ready(params)
    elapsed = time.perf_counter()-started
    return params, elapsed


def save_checkpoint(out, params, metadata):
    import numpy as np
    arrays = {f'{name}{i}': np.asarray(value) for i, pair in enumerate(params)
              for name, value in zip(('w', 'b'), pair)}
    if not all(np.all(np.isfinite(v)) for v in arrays.values()):
        raise RuntimeError('training produced nonfinite weights')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('wb') as output:
        np.savez_compressed(output, **arrays, metadata=json.dumps(metadata))
    out.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
