"""TensorFlow graph construction for the gTLO Bellman update.

This module extends the standard DQN ``build_train`` function to support
two separate Q-heads (qt, qc) used by the gTLO algorithm.

Variable-name conventions (matching the paper):
    qt   expected max treasure-reward Q-value per action
    qc   expected steps-cost Q-value, conditioned on treasure threshold
    ct   treasure-condition (threshold encoded in the observation)
    ga   greedy action

Action-selection rule (Eq. 7 of the paper):
    if max_a(qt(a)) < ct:
        ga = argmax_a(qt(a))
    else:
        ga = argmax_a(qc(a))   for actions a with qt(a) >= ct
"""
import tensorflow as tf
from gym.spaces import MultiDiscrete

from stable_baselines.common import tf_util

# ---------------------------------------------------------------------------
# Constants for the gTLO Bellman target computation
# ---------------------------------------------------------------------------

# Lower-bound clip applied to qt when selecting the best threshold-satisfying
# action from the target network.  Must be lower than any achievable qt value.
_QT_CLIP_MIN = -999

# Fill value used to heavily penalise actions that do not meet the threshold
# constraint in the masked qc matrix.  Assumes that the true max qc > -100.
_QC_MASK_FILL = 100


def build_act(q_func, ob_space, ac_space, stochastic_ph, update_eps_ph, sess):
    """Create the act function.

    Args:
        q_func: DQNPolicy — the policy.
        ob_space: Gym observation space.
        ac_space: Gym action space.
        stochastic_ph: TensorFlow bool placeholder for stochastic/deterministic toggle.
        update_eps_ph: TensorFlow float placeholder for epsilon-greedy update.
        sess: TensorFlow session.

    Returns:
        Tuple ``(act, obs_phs)`` where ``act`` selects an action given an
        observation and ``obs_phs`` is ``(obs_ph, processed_obs_ph)``.
    """
    eps = tf.get_variable("eps", (), initializer=tf.constant_initializer(0))

    policy = q_func(sess, ob_space, ac_space, 1, 1, None)
    obs_phs = (policy.obs_ph, policy.processed_obs)
    deterministic_actions = tf.argmax(policy.q_values, axis=1)

    batch_size = tf.shape(policy.obs_ph)[0]
    n_actions = ac_space.nvec if isinstance(ac_space, MultiDiscrete) else ac_space.n
    random_actions = tf.random_uniform(tf.stack([batch_size]), minval=0, maxval=n_actions, dtype=tf.int64)
    chose_random = tf.random_uniform(tf.stack([batch_size]), minval=0, maxval=1, dtype=tf.float32) < eps
    stochastic_actions = tf.where(chose_random, random_actions, deterministic_actions)

    output_actions = tf.cond(stochastic_ph, lambda: stochastic_actions, lambda: deterministic_actions)
    update_eps_expr = eps.assign(tf.cond(update_eps_ph >= 0, lambda: update_eps_ph, lambda: eps))
    _act = tf_util.function(
        inputs=[policy.obs_ph, stochastic_ph, update_eps_ph],
        outputs=output_actions,
        givens={update_eps_ph: -1.0, stochastic_ph: True},
        updates=[update_eps_expr],
    )

    def act(obs, stochastic=True, update_eps=-1):
        return _act(obs, stochastic, update_eps)

    return act, obs_phs


def build_act_with_param_noise(q_func, ob_space, ac_space, stochastic_ph, update_eps_ph, sess,
                               param_noise_filter_func=None):
    """Parameter-space noise variant of build_act (not implemented)."""
    raise NotImplementedError


def build_train(q_func, ob_space, ac_space, optimizer, sess, grad_norm_clipping=None,
                gamma=1.0, double_q=True, scope="deepq", reuse=None,
                param_noise=False, param_noise_filter_func=None, full_tensorboard_log=False):
    """Create the train function for gTLO-aware DQN.

    Extends the standard stable-baselines ``build_train`` with support for
    the two-objective Bellman update used by gTLO.  When the policy exposes
    ``qt`` and ``qc`` attributes (detected via ``hasattr(step_model, 'qt')``),
    per-objective TD errors and a threshold-constrained target are computed.

    Args:
        q_func: DQNPolicy class.
        ob_space: Gym observation space.
        ac_space: Gym action space.
        optimizer: TF optimizer.
        sess: TensorFlow session.
        grad_norm_clipping: Clip gradient norm to this value (``None`` = off).
        gamma: Discount factor.
        double_q: Whether to use Double DQN targets.
        scope: Variable scope name.
        reuse: Whether to reuse existing variables.
        param_noise: Whether to use parameter-space noise.
        param_noise_filter_func: Filter function for parameter noise.
        full_tensorboard_log: Enable extended TensorBoard histograms.

    Returns:
        Tuple ``(act_f, train, update_target, step_model)``.
    """
    n_actions = ac_space.nvec if isinstance(ac_space, MultiDiscrete) else ac_space.n
    with tf.variable_scope("input", reuse=reuse):
        stochastic_ph = tf.placeholder(tf.bool, (), name="stochastic")
        update_eps_ph = tf.placeholder(tf.float32, (), name="update_eps")

    with tf.variable_scope(scope, reuse=reuse):
        if param_noise:
            act_f, obs_phs = build_act_with_param_noise(q_func, ob_space, ac_space, stochastic_ph, update_eps_ph, sess,
                                                        param_noise_filter_func=param_noise_filter_func)
        else:
            act_f, obs_phs = build_act(q_func, ob_space, ac_space, stochastic_ph, update_eps_ph, sess)

        with tf.variable_scope("step_model", reuse=True, custom_getter=tf_util.outer_scope_getter("step_model")):
            step_model = q_func(sess, ob_space, ac_space, 1, 1, None, reuse=True, obs_phs=obs_phs)
        q_func_vars = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES,
                                        scope=tf.get_variable_scope().name + "/model")
        with tf.variable_scope("target_q_func", reuse=False):
            target_policy = q_func(sess, ob_space, ac_space, 1, 1, None, reuse=False)
        target_q_func_vars = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES,
                                               scope=tf.get_variable_scope().name + "/target_q_func")

        double_obs_ph = target_policy.obs_ph

    with tf.variable_scope("loss", reuse=reuse):
        generalizedTLO = hasattr(step_model, 'qt')

        act_t_ph = tf.placeholder(tf.int32, [None], name="action")
        done_mask_ph = tf.placeholder(tf.float32, [None], name="done")
        if generalizedTLO:
            rew_t_ph = tf.placeholder(tf.float32, [None, 2], name="reward")
            importance_weights_ph = tf.placeholder(tf.float32, [None, 2], name="weight")
        else:
            rew_t_ph = tf.placeholder(tf.float32, [None], name="reward")
            importance_weights_ph = tf.placeholder(tf.float32, [None], name="weight")

        # Q-values for the actions that were actually taken at time t
        if generalizedTLO:
            qt = step_model.qt
            qc = step_model.qc
            # Threshold extracted from the observation (encoded in extra_features[:, 0])
            t_thresh = step_model.thresh[:, 0]

            # Stack qt and qc selections into a [batch, 2] tensor
            q_t_selected = tf.concat([
                tf.reduce_sum(qt * tf.one_hot(act_t_ph, n_actions), axis=1),
                tf.reduce_sum(qc * tf.one_hot(act_t_ph, n_actions), axis=1),
            ], axis=0)
            q_t_selected = tf.transpose(tf.reshape(q_t_selected, [2, -1]))
        else:
            q_t_selected = tf.reduce_sum(step_model.q_values * tf.one_hot(act_t_ph, n_actions), axis=1)

        # ---- Compute best next-state values from target network ----
        if generalizedTLO:
            # (1) Clip qt of tp1 actions to at most the threshold, then take the max.
            #     This selects the "best threshold-satisfying" action.
            qt_tp1_clipped = tf.clip_by_value(
                target_policy.qt,
                clip_value_min=_QT_CLIP_MIN,
                clip_value_max=tf.reshape(t_thresh, [-1, 1]),
            )
            max_qt_tp1 = tf.reduce_max(qt_tp1_clipped, axis=1)

            # (2) Boolean mask: which actions achieve the max clipped qt?
            thresh_mask = tf.equal(qt_tp1_clipped, tf.reshape(max_qt_tp1, [-1, 1]))

            # (3) Build masked qc matrix: actions not meeting the constraint get a
            #     very negative value so they cannot be selected as the best action.
            #     Formula: (mask * _QC_MASK_FILL) - _QC_MASK_FILL + qc
            #              = qc                        where mask == 1
            #              = qc - _QC_MASK_FILL        where mask == 0  (very low)
            qc_tp1_masked = (tf.cast(thresh_mask, tf.float32) * _QC_MASK_FILL) - _QC_MASK_FILL + target_policy.qc

            # (4) Off-policy target vectors: standard update for qt, masked update for qc
            q_tp1_best_masked = tf.concat([
                (1.0 - done_mask_ph) * tf.reduce_max(target_policy.qt, axis=1),
                (1.0 - done_mask_ph) * tf.reduce_max(qc_tp1_masked, axis=1),
            ], axis=0)
            q_tp1_best_masked = tf.transpose(tf.reshape(q_tp1_best_masked, [2, -1]))
        else:
            q_tp1_best = tf.reduce_max(target_policy.q_values, axis=1)
            q_tp1_best_masked = (1.0 - done_mask_ph) * q_tp1_best

        # ---- Bellman error and loss ----
        if generalizedTLO:
            q_t_selected_target = rew_t_ph + gamma * q_tp1_best_masked
            td_error = q_t_selected - tf.stop_gradient(q_t_selected_target)
            errors_t = tf_util.huber_loss(td_error[:, 0])
            errors_c = tf_util.huber_loss(td_error[:, 1])
            weighted_error = tf.reduce_sum([
                tf.reduce_mean(importance_weights_ph[:, 0] * errors_t),
                tf.reduce_mean(importance_weights_ph[:, 1] * errors_c),
            ])
        else:
            q_t_selected_target = rew_t_ph + gamma * q_tp1_best_masked
            td_error = q_t_selected - tf.stop_gradient(q_t_selected_target)
            errors = tf_util.huber_loss(td_error)
            weighted_error = tf.reduce_mean(importance_weights_ph * errors)

        tf.summary.scalar("loss", weighted_error)
        if full_tensorboard_log:
            tf.summary.histogram("td_error", td_error)

        # Periodically copy Q-network weights to the target network
        update_target_expr = []
        for var, var_target in zip(sorted(q_func_vars, key=lambda v: v.name),
                                   sorted(target_q_func_vars, key=lambda v: v.name)):
            update_target_expr.append(var_target.assign(var))
        update_target_expr = tf.group(*update_target_expr)

        gradients = optimizer.compute_gradients(weighted_error, var_list=q_func_vars)
        if grad_norm_clipping is not None:
            for i, (grad, var) in enumerate(gradients):
                if grad is not None:
                    gradients[i] = (tf.clip_by_norm(grad, grad_norm_clipping), var)

    with tf.variable_scope("input_info", reuse=False):
        tf.summary.scalar('rewards', tf.reduce_mean(rew_t_ph))
        tf.summary.scalar('importance_weights', tf.reduce_mean(importance_weights_ph))
        if full_tensorboard_log:
            tf.summary.histogram('rewards', rew_t_ph)
            tf.summary.histogram('importance_weights', importance_weights_ph)
            if tf_util.is_image(obs_phs[0]):
                tf.summary.image('observation', obs_phs[0])
            elif len(obs_phs[0].shape) == 1:
                tf.summary.histogram('observation', obs_phs[0])

    optimize_expr = optimizer.apply_gradients(gradients)
    summary = tf.summary.merge_all()

    train = tf_util.function(
        inputs=[
            obs_phs[0],
            act_t_ph,
            rew_t_ph,
            target_policy.obs_ph,
            double_obs_ph,
            done_mask_ph,
            importance_weights_ph,
        ],
        outputs=[summary, td_error],
        updates=[optimize_expr],
    )
    update_target = tf_util.function([], [], updates=[update_target_expr])

    return act_f, train, update_target, step_model
