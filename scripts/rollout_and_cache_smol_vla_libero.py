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

Addendum: Model internals cache

In addition to the above, the script computes and caches gradient-based model internals at every step where the model is called
(controlled by --n_action_steps). All internals are stored in trajectory.h5 indexed by model-call number, not env step. The
dataset model-call-timesteps maps each model-call row back to its env step index.

The scalar objective used for all gradient computations is S = ||v_t||^2 where v_t is the predicted flow-matching velocity at
the first denoising step (t = 1.0).

model-call-timesteps — shape (n_calls,), dtype int32. Env step index of each model call.

latent-patch-saliency — shape (n_calls, n_patches), dtype float32. ||∂S/∂F_i||_2 where F_i ∈ R^{d_embed} is the output of the
vision patch embedding layer before the ViT encoder. n_patches = 1024 patches/camera × 2 cameras = 2048 (first 1024 = cam
"image", last 1024 = cam "image2").

pixel-patch-saliency — shape (n_calls, n_patches), dtype float32. ||∂S/∂P_i||_2 where P_i are raw pixel values of patch i.
Computed via the chain rule through the Conv2d weight W: ∂S/∂P_i = W^T @ ∂S/∂F_i.

decoder-attention-maps — shape (n_calls, n_layers, n_heads, total_seq, total_seq), dtype float32. Post-softmax attention matrix
assembled as a full block matrix. Block layout:
            prefix_len          suffix_len
            ┌──────────────────┬───────────────┐
prefix      │ prefix self-attn │  0 (masked)   │
            ├──────────────────┼───────────────┤
actions     │  action→prefix   │  action self  │
            └──────────────────┴───────────────┘
Cross-attention layers have zeros in the bottom-right block. For this checkpoint: total_seq = 191, prefix_len = 141, suffix_len
= 50, n_layers = 32, n_heads = 15.

decoder-attention-grads — same shape as decoder-attention-maps. Stores ∂S/∂A^{LH} with the same block layout.

vision-attention-maps — shape (n_calls, n_images, n_vis_layers, n_vis_heads, n_patches, n_patches), dtype float16. Post-softmax
attention from the SigLIP ViT encoder, captured per image, layer, and head. For this checkpoint: n_images = 2, n_vis_layers =
12, n_vis_heads = 12, n_patches = 1024. Stored as float16 due to size (~600 MB per image per call).

vision-attention-grads — same shape as vision-attention-maps, dtype float16. Stores ∂S/∂A^{LH} for each vision encoder layer and
head.



"""

import argparse
import datetime
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import add_envs_task, check_env_attributes_and_types, preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.utils.io_utils import write_video

POLICY_PATH = "HuggingFaceVLA/smolvla_libero"


def parse_args():
    parser = argparse.ArgumentParser(description="Rollout smolVLA on a LIBERO task and cache trajectory data.")
    parser.add_argument("--env.task", dest="env_task", type=str, default="libero_object",
                        help="LIBERO suite name (e.g. libero_object, libero_spatial)")
    parser.add_argument("--env.task_id", dest="env_task_id", type=int, default=0,
                        help="Task index within the suite (0-indexed)")
    parser.add_argument("--n_action_steps", dest="n_action_steps", type=int, default=20,
                        help="How many actions to execute per model call (action chunking horizon). "
                             "Model internals are only cached on steps where the model is called.")
    parser.add_argument("--device", dest="device", type=str, default="cuda:1",
                        help="Torch device to run inference on (e.g. cuda:0, cuda:1, cpu).")
    return parser.parse_args()


def compute_saliency(policy, obs_batch):
    """
    Gradient-based saliency at the first flow-matching step (t = 1.0).

    Patch saliency
    --------------
    A pre-hook on SmolVLMEncoder replaces its input (F_i, the output of
    SmolVLMVisionEmbeddings) with a float32 leaf tensor.  S = ||v_t||^2 is
    back-propped and per-patch gradient L2 norms are computed.
    Pixel-patch saliency uses the chain rule through the Conv2d weight W:
        dS/dP_i  =  W^T @ dS/dF_i   =>   ||dS/dF_i @ W||_2

    Attention maps & gradients
    --------------------------
    eager_attention_forward is temporarily patched to capture post-softmax
    probs (float32, retain_grad) during both the prefix phase and the denoise
    step via two separate flag-gated lists.

    The two captures are assembled into a single (total_seq x total_seq)
    block matrix per layer / head:

        col:  prefix_len          suffix_len
              ┌────────────────┬─────────────┐
    prefix    │  prefix_self   │  0 (masked) │
              ├────────────────┼─────────────┤
    actions   │  action→prefix │ action_self │  ← zero for cross-attn layers
              └────────────────┴─────────────┘

    For cross-attention layers the bottom-right block is zero because those
    layers only route action queries to prefix keys.

    Parameters
    ----------
    policy : SmolVLAPolicy
    obs_batch : dict  (post-preprocessor, same as passed to select_action)

    Returns
    -------
    latent_sal       : np.ndarray (n_total_patches,)
    pixel_sal        : np.ndarray (n_total_patches,)
    decoder_attn_maps  : np.ndarray (n_layers, n_heads, total_seq, total_seq)
    decoder_attn_grads : np.ndarray (n_layers, n_heads, total_seq, total_seq)
    vision_attn_maps   : np.ndarray (n_images, n_vis_layers, n_vis_heads, n_patches, n_patches) float16
    vision_attn_grads  : np.ndarray same shape, float16
    """
    flow_model = policy.model  # VLAFlowMatching
    vlm_with_expert = flow_model.vlm_with_expert
    vlm = vlm_with_expert.get_vlm_model()
    vision_emb = vlm.vision_model.embeddings  # SmolVLMVisionEmbeddings
    encoder = vlm.vision_model.encoder        # SmolVLMEncoder

    # Conv2d weight reshaped to (embed_dim, 3*patch_size^2) for the chain rule.
    W = vision_emb.patch_embedding.weight.detach().float().reshape(vision_emb.embed_dim, -1)

    captured_F = []   # float32 leaf tensors, one per image
    cap_prefix  = {'active': False, 'probs': []}  # prefix self-attention phase
    cap_denoise = {'active': False, 'probs': []}  # denoise step phase
    vis_attn_probs = []   # vision encoder attention probs, one per (image, layer) call
    hooks = []

    # ---- vision encoder attention hooks ------------------------------------
    # Force eager attention on the vision encoder so attn_weights is non-None.
    # Hooks fire once per SmolVLMVisionAttention layer per image processed.
    vision_config = vlm.vision_model.config
    _orig_attn_impl = vision_config._attn_implementation
    vision_config._attn_implementation = "eager"

    def _vision_attn_hook(module, input, output):
        # output = (attn_output, attn_weights)  shape: (B, H, n_patches, n_patches)
        attn_weights = output[1]
        if attn_weights is not None:
            w = attn_weights.float()
            w.retain_grad()
            vis_attn_probs.append(w)

    for layer in encoder.layers:
        hooks.append(layer.self_attn.register_forward_hook(_vision_attn_hook))

    # ---- patch-saliency hook ------------------------------------------------
    def _encoder_pre_hook(module, args, kwargs):
        inputs_embeds = kwargs.get("inputs_embeds", args[0] if args else None)
        model_dtype = inputs_embeds.dtype
        F_leaf = inputs_embeds.detach().float().requires_grad_(True)
        captured_F.append(F_leaf)
        F_enc = F_leaf.to(model_dtype)
        if args:
            return (F_enc, *args[1:]), kwargs
        return args, {**kwargs, "inputs_embeds": F_enc}

    hooks.append(encoder.register_forward_pre_hook(_encoder_pre_hook, with_kwargs=True))

    # ---- attention-capture patch --------------------------------------------
    # Replaces eager_attention_forward on the instance (restored in finally).
    # When a capture flag is active the post-softmax probs tensor is promoted
    # to float32, retain_grad() is called, and it is appended to the
    # corresponding list.
    def _patched_eager(attention_mask, batch_size, head_dim,
                       query_states, key_states, value_states):
        n_heads   = vlm_with_expert.num_attention_heads
        n_kv_heads = vlm_with_expert.num_key_value_heads
        n_groups  = n_heads // n_kv_heads
        kv_len    = key_states.shape[1]

        key_states = (
            key_states[:, :, :, None, :]
            .expand(batch_size, kv_len, n_kv_heads, n_groups, head_dim)
            .reshape(batch_size, kv_len, n_heads, head_dim)
        )
        value_states = (
            value_states[:, :, :, None, :]
            .expand(batch_size, kv_len, n_kv_heads, n_groups, head_dim)
            .reshape(batch_size, kv_len, n_heads, head_dim)
        )

        q = query_states.to(torch.float32).transpose(1, 2)
        k = key_states.to(torch.float32).transpose(1, 2)
        att = torch.matmul(q, k.transpose(2, 3)) * (head_dim ** -0.5)
        att = torch.where(attention_mask[:, None, :, :], att,
                          torch.full_like(att, torch.finfo(torch.float32).min))
        probs = torch.nn.functional.softmax(att, dim=-1)  # (B, H, q, kv)

        active_cap = cap_prefix if cap_prefix['active'] else \
                     cap_denoise if cap_denoise['active'] else None
        if active_cap is not None:
            probs_f32 = probs.float()
            probs_f32.retain_grad()
            active_cap['probs'].append(probs_f32)
            probs = probs_f32.to(value_states.dtype)
        else:
            probs = probs.to(value_states.dtype)

        v = value_states.permute(0, 2, 1, 3)
        out = torch.matmul(probs, v)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, -1, n_heads * head_dim)
        return out

    vlm_with_expert.eager_attention_forward = _patched_eager

    try:
        with torch.enable_grad():
            images, img_masks = policy.prepare_images(obs_batch)
            state = policy.prepare_state(obs_batch)
            lang_tokens = obs_batch[OBS_LANGUAGE_TOKENS]
            lang_masks  = obs_batch[OBS_LANGUAGE_ATTENTION_MASK]

            bsize  = state.shape[0]
            device = state.device

            noise = flow_model.sample_noise(
                (bsize, flow_model.config.chunk_size, flow_model.config.max_action_dim), device
            )

            prefix_embs, prefix_pad_masks, prefix_att_masks = flow_model.embed_prefix(
                images, img_masks, lang_tokens, lang_masks, state=state
            )
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

            # Capture prefix self-attention (fill_kv_cache=True).
            cap_prefix['active'] = True
            _, past_key_values = flow_model.vlm_with_expert.forward(
                attention_mask=prefix_att_2d_masks,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=flow_model.config.use_cache,
                fill_kv_cache=True,
            )
            cap_prefix['active'] = False

            # Capture action attention during the denoise step.
            cap_denoise['active'] = True
            time_tensor = torch.ones(bsize, dtype=torch.float32, device=device)
            v_t = flow_model.denoise_step(
                x_t=noise,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=time_tensor,
            )
            cap_denoise['active'] = False

            S = v_t.pow(2).sum()
            S.backward()

        # ---- patch saliency -------------------------------------------------
        latent_parts, pixel_parts = [], []
        W_dev = W.to(device)
        for F_leaf in captured_F:
            if F_leaf.grad is None:
                continue
            g = F_leaf.grad
            latent_parts.append(g.norm(dim=-1))
            pixel_parts.append((g @ W_dev).norm(dim=-1))

        latent_sal = torch.cat(latent_parts, dim=1)[0].detach().cpu().numpy()
        pixel_sal  = torch.cat(pixel_parts,  dim=1)[0].detach().cpu().numpy()

        # ---- assemble full (total_seq x total_seq) attention block ----------
        # cap_prefix['probs'][l]  : (B, H, prefix_len, prefix_len)
        # cap_denoise['probs'][l] : (B, H, suffix_len, kv_len)
        #   kv_len = prefix_len + suffix_len  for self-attn layers
        #   kv_len = prefix_len               for cross-attn layers
        n_layers = len(cap_prefix['probs'])
        if n_layers > 0 and len(cap_denoise['probs']) == n_layers:
            n_heads_out = cap_prefix['probs'][0].shape[1]
            prefix_len  = cap_prefix['probs'][0].shape[2]
            suffix_len  = cap_denoise['probs'][0].shape[2]
            total_seq   = prefix_len + suffix_len

            decoder_attn_maps  = np.zeros((n_layers, n_heads_out, total_seq, total_seq), dtype=np.float32)
            decoder_attn_grads = np.zeros((n_layers, n_heads_out, total_seq, total_seq), dtype=np.float32)

            for l in range(n_layers):
                pp = cap_prefix['probs'][l]   # (B, H, prefix_len, prefix_len)
                pd = cap_denoise['probs'][l]  # (B, H, suffix_len, kv_len)
                kv = pd.shape[3]

                # Top-left block: prefix self-attention
                decoder_attn_maps[l, :, :prefix_len, :prefix_len] = (
                    pp[0].detach().cpu().float().numpy()
                )
                # Bottom block: action attention (right-padded with zeros for cross-attn layers)
                decoder_attn_maps[l, :, prefix_len:, :kv] = (
                    pd[0].detach().cpu().float().numpy()
                )

                if pp.grad is not None:
                    decoder_attn_grads[l, :, :prefix_len, :prefix_len] = (
                        pp.grad[0].cpu().float().numpy()
                    )
                if pd.grad is not None:
                    decoder_attn_grads[l, :, prefix_len:, :kv] = (
                        pd.grad[0].cpu().float().numpy()
                    )
        else:
            decoder_attn_maps = decoder_attn_grads = np.zeros((0,), dtype=np.float32)

        # ---- vision encoder attention maps & gradients ----------------------
        # vis_attn_probs is a flat list of length (n_images * n_vis_layers).
        # Entries arrive in order: all layers for image 0, then all layers for image 1.
        n_vis_layers = len(encoder.layers)
        n_images = len(vis_attn_probs) // n_vis_layers if n_vis_layers > 0 else 0
        if n_images > 0:
            n_vis_heads  = vis_attn_probs[0].shape[1]
            n_patches    = vis_attn_probs[0].shape[2]
            vision_attn_maps  = np.zeros((n_images, n_vis_layers, n_vis_heads, n_patches, n_patches), dtype=np.float16)
            vision_attn_grads = np.zeros_like(vision_attn_maps)
            for img_idx in range(n_images):
                for l in range(n_vis_layers):
                    p = vis_attn_probs[img_idx * n_vis_layers + l]
                    vision_attn_maps[img_idx, l] = p[0].detach().cpu().float().numpy().astype(np.float16)
                    if p.grad is not None:
                        vision_attn_grads[img_idx, l] = p.grad[0].cpu().float().numpy().astype(np.float16)
        else:
            vision_attn_maps = vision_attn_grads = np.zeros((0,), dtype=np.float16)

        return latent_sal, pixel_sal, decoder_attn_maps, decoder_attn_grads, vision_attn_maps, vision_attn_grads

    finally:
        vision_config._attn_implementation = _orig_attn_impl
        del vlm_with_expert.eager_attention_forward  # restore class-level method
        for h in hooks:
            h.remove()


def main():
    args = parse_args()
    task = args.env_task
    task_id = args.env_task_id

    # Set up output directory
    now = datetime.datetime.now()
    timestamp = now.strftime("%Y-%m-%d-%H-%M-%S")
    out_dir = Path(f"outputs/libero_smol_vla_trajs/{timestamp}-{task}-{task_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"

    print(f"Output directory: {out_dir}")

    # Build environment config restricted to the requested task_id
    env_cfg = LiberoEnv(task=task, task_ids=[task_id])

    # Load policy config from HuggingFace Hub
    print(f"Loading policy config from {POLICY_PATH} ...")
    policy_cfg = PreTrainedConfig.from_pretrained(POLICY_PATH)
    policy_cfg.pretrained_path = POLICY_PATH
    policy_cfg.device = args.device
    policy_cfg.n_action_steps = args.n_action_steps

    # Create the vectorised environment (1 env, specific task_id)
    print(f"Creating LIBERO environment: task={task}, task_id={task_id}")
    envs_dict = make_env(env_cfg, n_envs=1, use_async_envs=False)
    env = envs_dict[task][task_id]

    # Load policy weights and build pre/post-processors (same code path as lerobot-eval)
    print("Loading policy weights ...")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
    policy.eval()

    preprocessor_overrides = {
        "device_processor": {"device": args.device},
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=POLICY_PATH,
        preprocessor_overrides=preprocessor_overrides,
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy_cfg
    )

    # -------------------------------------------------------------------------
    # Rollout loop
    # -------------------------------------------------------------------------
    print("Running rollout ...")
    policy.reset()
    observation, info = env.reset(seed=[42])
    check_env_attributes_and_types(env)

    max_steps = env.call("_max_episode_steps")[0]
    cam_names = ["image", "image2"]

    raw_imgs = {cam: [] for cam in cam_names}   # native-resolution uint8 frames for mp4
    all_frames = {cam: [] for cam in cam_names}  # 512x512 uint8 frames for jpg cache
    all_states = []          # 8-D state vector seen by the model at each step
    all_actions = []         # 7-D action applied at each step
    # Model internals — only populated on steps where the model is called.
    all_model_call_timesteps = []  # env step indices at which the model was called
    all_latent_saliency      = []
    all_pixel_saliency       = []
    all_decoder_attn_maps    = []
    all_decoder_attn_grads   = []
    all_vision_attn_maps     = []
    all_vision_attn_grads    = []

    done = False
    step = 0
    prompt_text = None  # captured on the first step

    with torch.no_grad():
        while not done and step < max_steps:
            # --- save raw camera images (before any processing) for the mp4 ---
            for cam in cam_names:
                raw_imgs[cam].append(observation["pixels"][cam][0].copy())  # (H, W, 3) uint8

            # --- standard preprocessing pipeline (mirrors lerobot-eval) ---
            obs = preprocess_observation(observation)
            obs = add_envs_task(env, obs)
            obs = env_preprocessor(obs)  # rotate images 180°, flatten robot state → 8-D

            if prompt_text is None:
                prompt_text = obs["task"][0]

            # --- save 512×512 frames (post-rotation, pre-normalisation) ---
            for cam in cam_names:
                key = f"observation.images.{cam}"
                img = obs[key][0]  # (3, H, W) float32 in [0, 1]
                img_512 = F.interpolate(
                    img.unsqueeze(0), size=(512, 512), mode="bilinear", align_corners=False
                ).squeeze(0)
                img_uint8 = (img_512 * 255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
                all_frames[cam].append(img_uint8)

            # --- save 8-D state seen by the model ---
            all_states.append(obs["observation.state"][0].cpu().numpy())  # (8,)

            # --- policy inference ---
            obs = preprocessor(obs)
            # Cache model internals only on steps where the model will be called.
            # compute_saliency uses torch.enable_grad() internally, which correctly
            # overrides the outer torch.no_grad() context for its duration.
            if policy._check_get_actions_condition():
                lat_sal, pix_sal, dec_attn_maps, dec_attn_grads, vis_attn_maps, vis_attn_grads = compute_saliency(policy, obs)
                all_model_call_timesteps.append(step)
                all_latent_saliency.append(lat_sal)
                all_pixel_saliency.append(pix_sal)
                all_decoder_attn_maps.append(dec_attn_maps)
                all_decoder_attn_grads.append(dec_attn_grads)
                all_vision_attn_maps.append(vis_attn_maps)
                all_vision_attn_grads.append(vis_attn_grads)
            with torch.inference_mode():
                action = policy.select_action(obs)
            action = postprocessor(action)
            action_transition = env_postprocessor({ACTION: action})
            action_numpy = action_transition[ACTION].to("cpu").numpy()  # (1, 7)
            all_actions.append(action_numpy[0])  # (7,)

            # --- step the environment ---
            observation, reward, terminated, truncated, info = env.step(action_numpy)
            done = bool(terminated[0] or truncated[0])
            step += 1

            if step % 50 == 0:
                print(f"  Step {step}/{max_steps}")

    success = bool(
        done
        and "final_info" in info
        and info["final_info"]["is_success"][0]
    )
    print(f"Rollout finished: {step} steps, success={success}")

    # -------------------------------------------------------------------------
    # Save language prompt
    # -------------------------------------------------------------------------
    (out_dir / "prompt.txt").write_text(prompt_text or "")
    print(f"Saved prompt: {prompt_text}")

    # -------------------------------------------------------------------------
    # Save mp4 videos (one per camera, native env resolution)
    # -------------------------------------------------------------------------
    fps = 30
    for cam in cam_names:
        video_path = out_dir / f"{cam}.mp4"
        write_video(str(video_path), np.stack(raw_imgs[cam]), fps=fps)
        print(f"Saved video: {video_path}")

    # -------------------------------------------------------------------------
    # Save 512×512 frames as jpg
    # -------------------------------------------------------------------------
    for cam in cam_names:
        cam_frames_dir = frames_dir / cam
        cam_frames_dir.mkdir(parents=True, exist_ok=True)
        for idx, frame in enumerate(all_frames[cam]):
            Image.fromarray(frame).save(cam_frames_dir / f"{idx}.jpg")
    print(f"Saved {len(all_frames['image'])} frames per camera to {frames_dir}/")

    # -------------------------------------------------------------------------
    # Save trajectory.h5
    # -------------------------------------------------------------------------
    traj_path = out_dir / "trajectory.h5"
    with h5py.File(traj_path, "w") as f:
        f.create_dataset("state", data=np.stack(all_states))    # (T, 8)
        f.create_dataset("action", data=np.stack(all_actions))  # (T, 7)
        n_calls = len(all_model_call_timesteps)
        f.create_dataset("model-call-timesteps", data=np.array(all_model_call_timesteps, dtype=np.int32))  # (n_calls,)
        f.create_dataset("latent-patch-saliency", data=np.stack(all_latent_saliency))           # (n_calls, n_patches)
        f.create_dataset("pixel-patch-saliency", data=np.stack(all_pixel_saliency))             # (n_calls, n_patches)
        f.create_dataset("decoder-attention-maps", data=np.stack(all_decoder_attn_maps))        # (n_calls, n_layers, n_heads, total_seq, total_seq)
        f.create_dataset("decoder-attention-grads", data=np.stack(all_decoder_attn_grads))      # same shape
        f.create_dataset("vision-attention-maps", data=np.stack(all_vision_attn_maps))          # (n_calls, n_images, n_vis_layers, n_vis_heads, n_patches, n_patches) float16
        f.create_dataset("vision-attention-grads", data=np.stack(all_vision_attn_grads))        # same shape
        f.attrs["n_model_calls"] = n_calls
        f.attrs["n_action_steps"] = args.n_action_steps
        f.attrs["task"] = task
        f.attrs["task_id"] = task_id
        f.attrs["n_steps"] = step
        f.attrs["success"] = success
    print(f"Saved trajectory: {traj_path}")

    env.close()
    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
