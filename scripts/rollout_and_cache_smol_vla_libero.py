"""
This string will contain design and pseudocode for what this script should do. It should be written with enough description that a language model can accurately implement it without needing to make additional design decisions. If there is already an implementation, the language model should read the design and pseudocode and identify any updates that need to be made to the code i.e. in case the design was updated but not the code. DO NOT CHANGE THIS INTRO TEXT. Only human collaborators should adjust this intro doc string.



scripts/rollout_and_cache_smol_vla_libero.py

This is a script that is meant to load the LIBERO checkpoint for smolVLA from within the LeRobot repo along with a specific environment indicated by arugments given by the user. To be specific the code paths to build and run the model should be shared with the code path to run the default lerobot-eval command given as follows.

lerobot-eval \
	--policy.path=HuggingFaceVLA/smolvla_libero \
	--env.type=libero \
	--env.task=libero_object \
	--env.task_ids='[0]' \
	--eval.batch_size=1 \
	--eval.n_episodes=3

However the command should have different arugments. Specifically here is an example command with all listed arguments.

uv run rollout_and_cache_smol_vla_libero.py \
        --env.task=libero_object \
        --env.task_id=0 \ # for now only one rollout per run of script

The script should output the following in the directory "outputs/libero_smol_vla_trajs/YYYY-MM-DD-hh-mm-ss-{env.task}-{task_id}"

Inside this directory two mp4s called "{cam_name}.mp4" should be made for either camera.
There should also be an h5 called trajectory.h5 that contains the robot state and actions from the environment (only include states that are seen by the model). 

Image observations from the model should be stored unnormalized in the shape recieved by the model (i.e. 512x512 for LIBERO smolVLA checkpoint) but they should be stored in a folder called "frames" where each frame is saved as {idx}.jpg.

"""


