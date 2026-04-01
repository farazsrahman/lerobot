lerobot-eval \
	--policy.path=HuggingFaceVLA/smolvla_libero \
	--env.type=libero \
	--env.task=libero_object \
	--env.task_ids='[0]' \
	--eval.batch_size=1 \
	--eval.n_episodes=3
