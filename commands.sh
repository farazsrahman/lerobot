lerobot-eval \
	--policy.path=HuggingFaceVLA/smolvla_libero \
	--env.type=libero \
	--env.task=libero_object \
	--env.task_ids='[0]' \
	--eval.batch_size=1 \
	--eval.n_episodes=3

# Rollout and cache smolVLA trajectory (151 steps, success=True on libero_object task_id=0)
uv run scripts/rollout_and_cache_smol_vla_libero.py \
	--env.task=libero_object \
	--env.task_id=0
