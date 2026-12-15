# Base loss evaluator class that other loss functions will inherit from
import torch
from data.AddBiomechanicsDataset import AddBiomechanicsDataset, OutputDataKeys, InputDataKeys, SkeletonNames
from typing import Dict, List, Optional
import numpy as np
from numpy import ndarray
import torch.nn as nn
import nimblephysics as nimble


class BaseLossEvaluator:
    dataset: AddBiomechanicsDataset

    losses: List[torch.Tensor]
    force_losses: List[torch.Tensor]
    peak_grf_losses: List[torch.Tensor]
    moment_losses: List[torch.Tensor]
    origin_moment_losses: List[torch.Tensor]
    cop_losses: List[torch.Tensor]
    contact_losses: List[torch.Tensor]
    force_offset_losses: List[torch.Tensor]
    phys_consistency_losses: List[torch.Tensor]
    tau_losses: List[torch.Tensor]

    force_reported_metrics: List[float]
    force_reported_metrics_x: List[float]
    force_reported_metrics_y: List[float]
    force_reported_metrics_z: List[float]
    moment_reported_metrics: List[float]
    cop_reported_metrics: List[float]
    origin_moment_reported_metrics: List[float]
    tau_reported_metrics: List[float]
    perjoint_tau_reported_metrics: List[ndarray]
    com_acc_reported_metrics: List[float]
    contact_reported_metrics: List[float]
    tau_supervised_reported_metrics: List[float]

    def __init__(self, dataset: AddBiomechanicsDataset, split: str):
        self.dataset = dataset
        self.split = split
        self.device = dataset.device
        self.ref_frame = dataset.ref_frame
        self.use_intermed_supervision = dataset.use_intermed_supervision
        self.normalize_inputs = dataset.normalize_inputs
        self.normalize_outputs = dataset.normalize_outputs

        # Aggregating losses across batches for dev set evaluation
        self.losses = []
        self.force_losses = []
        self.peak_grf_losses = []
        self.moment_losses = []
        self.origin_moment_losses = []
        self.cop_losses = []
        self.contact_losses = []
        self.force_offset_losses = []
        self.phys_consistency_losses = []
        self.tau_losses = []

        # Aggregating reported metrics for dev set evaluation
        self.force_reported_metrics = []
        self.force_reported_metrics_x = []
        self.force_reported_metrics_y = []
        self.force_reported_metrics_z = []
        self.moment_reported_metrics = []
        self.cop_reported_metrics = []
        self.origin_moment_reported_metrics = []
        self.tau_reported_metrics = []
        self.perjoint_tau_reported_metrics = []
        self.com_acc_reported_metrics = []
        self.contact_reported_metrics = []
        self.tau_supervised_reported_metrics = []

        self.components = {
        0: "right-x",
        1: "right-y",
        2: "right-z",
        3: "left-x",
        4: "left-y",
        5: "left-z"
        }
        
        self.dof_names = SkeletonNames.DOF_NAMES

    # Helper functions to calculate losses
    @staticmethod
    def get_squared_diff_mean_vector(output_tensor: torch.Tensor, label_tensor: torch.Tensor, batch_activity_type_weights: torch.Tensor) -> torch.Tensor:
        if output_tensor.shape != label_tensor.shape:
            raise ValueError(f'Output and label tensors must have the same shape: output shape = {output_tensor.shape} label shape = {label_tensor.shape}')
        if len(output_tensor.shape) != 3:
            raise ValueError('Output and label tensors must be 3-dimensional')
        if output_tensor.shape[0] * output_tensor.shape[1] * output_tensor.shape[2] == 0:
            raise ValueError('Output and label tensors must not be empty')
        
        squared_diff = (output_tensor - label_tensor) ** 2

        if batch_activity_type_weights is not None:  # apply activity imbalance weighting
            assert squared_diff.shape[0] == batch_activity_type_weights.shape[0], "Batch size mismatch between data and activity type weights tensor"
            batch_activity_type_weights = batch_activity_type_weights.view(-1, 1, 1)  # broadcast for time and feat dims
            squared_diff = squared_diff * batch_activity_type_weights
            
        loss = torch.mean(squared_diff, dim=(0,1))  # along batch size and time step
        return loss

    @staticmethod
    def get_mask_by_threes(tensor: torch.Tensor, threshold: float = 0.0) -> torch.Tensor:
        with torch.no_grad():
            if len(tensor.shape) != 3:
                raise ValueError('Mask tensor must be 3-dimensional')
            if tensor.shape[0] * tensor.shape[1] * tensor.shape[2] == 0:
                raise ValueError('Mask tensor must not be empty')
            if tensor.shape[-1] % 3 != 0:
                raise ValueError('Mask tensor must have a final dimension divisible by 3')

            # Reshape the tensor so that the last dimension is split into chunks of 3
            reshaped_tensor = tensor.view(tensor.shape[0], tensor.shape[1], -1, 3)

            # Compute the norm over the last dimension
            norms = torch.norm(reshaped_tensor, dim=-1)

            # Create a mask where the norm is greater than the threshold
            mask = (norms > threshold).float()

            # Expand the mask to cover the original last dimension size
            expanded_mask = mask.unsqueeze(3).expand(-1, -1, -1, 3)
            # print(f"{expanded_mask.shape=}")
            # Reshape the expanded mask back to the original tensor shape
            return expanded_mask.reshape(tensor.shape)

    @staticmethod
    def get_mean_norm_error(output_tensor: torch.Tensor, label_tensor: torch.Tensor, vec_size: int = 3) -> torch.Tensor:
        if output_tensor.shape != label_tensor.shape:
            raise ValueError('Output and label tensors must have the same shape')
        if len(output_tensor.shape) != 3:
            raise ValueError('Output and label tensors must be 3-dimensional')
        if output_tensor.shape[0] * output_tensor.shape[1] * output_tensor.shape[2] == 0:
            raise ValueError('Output and label tensors must not be empty')
        if output_tensor.shape[-1] % vec_size != 0:
            raise ValueError('Tensors must have a final dimension divisible by vec_size=' + str(vec_size))

        diffs = output_tensor - label_tensor

        # Reshape the tensor so that the last dimension is split into chunks of `vec_size`
        reshaped_tensor = diffs.view(diffs.shape[0], diffs.shape[1], -1, vec_size)

        # Compute the norm over the last dimension
        #norms = torch.norm(reshaped_tensor[:,-1:,:,:], dim=3)
        norms = torch.norm(reshaped_tensor[:,:,:,:], dim=3)  # over all frames

        # Compute the mean norm over all the dimensions
        mean_norm = torch.mean(norms)

        return mean_norm

    @staticmethod
    def get_com_acc_error(output_force_tensor: torch.Tensor, label_force_tensor: torch.Tensor) -> torch.Tensor:
        if output_force_tensor.shape != label_force_tensor.shape:
            raise ValueError('Output and label tensors must have the same shape')
        if len(output_force_tensor.shape) != 3:
            raise ValueError('Output and label tensors must be 3-dimensional')
        if output_force_tensor.shape[0] * output_force_tensor.shape[1] * output_force_tensor.shape[2] == 0:
            raise ValueError('Output and label tensors must not be empty')
        if output_force_tensor.shape[-1] != 6:
            raise ValueError('Output and label tensors must have a 6 dimensional final dimension')

        # Compute the mean norm over all the dimensions
        output_force_sum = output_force_tensor[:, :, :3] + output_force_tensor[:, :, 3:]
        label_force_sum = label_force_tensor[:, :, :3] + label_force_tensor[:, :, 3:]

        return BaseLossEvaluator.get_mean_norm_error(output_force_sum, label_force_sum, vec_size=3)

    @staticmethod
    def compute_contact_class_loss(output_tensor: torch.Tensor, label_tensor: torch.Tensor, batch_activity_type_weights: torch.Tensor) -> torch.Tensor:
        if output_tensor.shape != label_tensor.shape:
            raise ValueError('Output and label tensors must have the same shape')
        if len(output_tensor.shape) != 3:
            raise ValueError('Output and label tensors must be 3-dimensional')
        if output_tensor.shape[0] * output_tensor.shape[1] * output_tensor.shape[2] == 0:
            raise ValueError('Output and label tensors must not be empty')

        if output_tensor.dtype != torch.float32:
            output_tensor = output_tensor.float()

        if batch_activity_type_weights is None:
            criterion = nn.BCELoss()
            classification_loss = criterion(output_tensor, label_tensor)
        else:  # apply activity imbalance weighting
            criterion = nn.BCELoss(reduction='none')
            classification_loss = criterion(output_tensor, label_tensor)
            batch_activity_type_weights = batch_activity_type_weights.view(-1, 1, 1)
            classification_loss = classification_loss * batch_activity_type_weights
            classification_loss = classification_loss.mean()
        
        return classification_loss

    @staticmethod
    def compute_f1_score(output_tensor: torch.Tensor, label_tensor: torch.Tensor, threshold: float = 0.5) -> float:
        if output_tensor.shape != label_tensor.shape:
            raise ValueError('Output and label tensors must have the same shape')
        if len(output_tensor.shape) != 3:
            raise ValueError('Output and label tensors must be 3-dimensional to begin with')
        if output_tensor.numel() == 0:
            raise ValueError('Output and label tensors must not be empty')

        # Flatten the tensors
        outputs_flat = output_tensor.view(-1)
        labels_flat = label_tensor.view(-1)

        # Convert probabilities to binary predictions based on the threshold
        predicted_labels = (outputs_flat > threshold).int()

        # Calculate True Positives (TP), False Positives (FP), and False Negatives (FN)
        TP = ((labels_flat == 1) & (predicted_labels == 1)).sum().item()
        FP = ((labels_flat == 0) & (predicted_labels == 1)).sum().item()
        FN = ((labels_flat == 1) & (predicted_labels == 0)).sum().item()

        # Calculate Precision and Recall
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0

        # Calculate F1 Score
        if precision + recall == 0:
            return 0.0
        f1 = 2 * (precision * recall) / (precision + recall)

        return f1
    
    @staticmethod
    def reverse_normalization(tensor: torch.Tensor, mean: np.ndarray, std: np.ndarray, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            tensor (torch.Tensor): The normalized tensor of shape (..., num_features).
            mean (np.ndarray): The mean used for normalization, shape (num_features,).
            std (np.ndarray): The standard deviation used for normalization, shape (num_features,).
            mask (torch.Tensor, optional): Binary mask of the same shape as `tensor`. 
                                            Elements with mask == 0 will remain 0 in the output.

        Returns:
            torch.Tensor: The tensor in the original scale, with masked values handled if a mask is provided.
        """
        mean_tensor = torch.tensor(mean, device=tensor.device, dtype=tensor.dtype)
        std_tensor = torch.tensor(std, device=tensor.device, dtype=tensor.dtype)

        # Reverse normalization: x_original = (x_normalized * std) + mean
        reversed_tensor = (tensor * std_tensor) + mean_tensor

        if mask is not None:
            assert mask.shape == reversed_tensor.shape, f"Mask shape ({mask.shape}) does not match data tensor shape ({reversed_tensor.shape})"
            reversed_tensor = reversed_tensor * mask

        return reversed_tensor
    
    @staticmethod
    def make_full_contact_mask(contact_pred: torch.Tensor, threshold: float = 0.5):
        assert contact_pred.shape[-1] == 2  # one contact pred for each foot
        pred_contact_mask = (contact_pred > threshold).float()  # convert to float tensor from bool tensor
        full_pred_contact_mask = torch.cat((pred_contact_mask[:,:,0].unsqueeze(-1),
                                    pred_contact_mask[:,:,0].unsqueeze(-1),
                                    pred_contact_mask[:,:,0].unsqueeze(-1),
                                    pred_contact_mask[:,:,1].unsqueeze(-1),
                                    pred_contact_mask[:,:,1].unsqueeze(-1),
                                    pred_contact_mask[:,:,1].unsqueeze(-1)), dim=-1)
        return full_pred_contact_mask

    @staticmethod
    def compute_tau_pred(batch: int, frame: int, num_frames: int, skel: nimble.dynamics.Skeleton, 
                         inputs: torch.Tensor, outputs: torch.Tensor, contact_bodies: List[nimble.dynamics.BodyNode], predicted_origin_moment: torch.Tensor, normalize_inputs: bool, normalize_outputs: bool, train_norm_stats: Dict[str, Dict[str, List]], full_predicted_contact_mask: torch.Tensor) -> ndarray:
        '''
        Computes the predicted joint torques from the predicted contact loads for a given batch and frame.
        NOTE: only works when in root frame
        '''
        # Set/get kinematics
        pos_ix = -1 if num_frames == 1 else frame
        pos = BaseLossEvaluator.reverse_normalization(inputs[InputDataKeys.POS], train_norm_stats[InputDataKeys.POS]['mean'], train_norm_stats[InputDataKeys.POS]['std']) if normalize_inputs else inputs[InputDataKeys.POS]
        skel.setPositions(pos[batch, pos_ix, :].to('cpu', non_blocking=True).numpy())
        vel = BaseLossEvaluator.reverse_normalization(inputs[InputDataKeys.VEL], train_norm_stats[InputDataKeys.VEL]['mean'], train_norm_stats[InputDataKeys.VEL]['std']) if normalize_inputs else inputs[InputDataKeys.VEL]
        skel.setVelocities(vel[batch, pos_ix, :].to('cpu', non_blocking=True).numpy())
        acc = BaseLossEvaluator.reverse_normalization(inputs[InputDataKeys.ACC], train_norm_stats[InputDataKeys.ACC]['mean'], train_norm_stats[InputDataKeys.ACC]['std']) if normalize_inputs else inputs[InputDataKeys.ACC]
        final_acc = acc[batch, pos_ix, :].to('cpu', non_blocking=True).numpy()
        
        # Get loads
        if normalize_outputs:
            origin_moment_data_mean = np.hstack((train_norm_stats[OutputDataKeys.GROUND_CONTACT_WRENCHES]['mean'][0:3], train_norm_stats[OutputDataKeys.GROUND_CONTACT_WRENCHES]['mean'][6:9]))
            origin_moment_data_std = np.hstack((train_norm_stats[OutputDataKeys.GROUND_CONTACT_WRENCHES]['std'][0:3], train_norm_stats[OutputDataKeys.GROUND_CONTACT_WRENCHES]['std'][6:9]))
            final_predicted_origin_moment = BaseLossEvaluator.reverse_normalization(predicted_origin_moment, origin_moment_data_mean, origin_moment_data_std, full_predicted_contact_mask)
        else:
            final_predicted_origin_moment = predicted_origin_moment
        origin_moment_guesses = final_predicted_origin_moment[batch, frame, :] * skel.getMass()  # need to reverse mass-normalize
        final_forces = BaseLossEvaluator.reverse_normalization(outputs[OutputDataKeys.GROUND_CONTACT_FORCES], train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['mean'], train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['std'], full_predicted_contact_mask) if normalize_outputs else outputs[OutputDataKeys.GROUND_CONTACT_FORCES]
        force_guesses = final_forces[batch, frame, :] * skel.getMass()  # need to reverse mass-normalize
        contact_wrench_guesses = torch.cat([origin_moment_guesses[0:3], force_guesses[0:3], origin_moment_guesses[3:6], force_guesses[3:6]], dim=-1)
        if contact_wrench_guesses.requires_grad:
            contact_wrench_guesses = contact_wrench_guesses.to('cpu', non_blocking=True).detach().numpy()
        else:
            contact_wrench_guesses = contact_wrench_guesses.to('cpu', non_blocking=True).numpy()
        contact_wrench_guesses_list = [contact_wrench_guesses[i * 6:i * 6 + 6] for i in
                                        range(len(contact_bodies))]
        
        # Perform ID
        # print(f"{final_acc=}")  # for debugging
        # print(f"{contact_bodies=}")
        # print(f"{contact_wrench_guesses_list=}")
        tau = skel.getInverseDynamicsFromPredictions(final_acc, contact_bodies, contact_wrench_guesses_list,
                                                        np.zeros(6))
        return tau
    
    @staticmethod
    def get_peak_grf_loss(
        output_force_tensor: torch.Tensor,
        label_force_tensor: torch.Tensor,
        label_contact_tensor: torch.Tensor,
        normalize_outputs: bool,
        train_norm_stats: Dict[str, Dict[str, List]],
        batch_activity_type_weights: Optional[torch.Tensor] = None,
        peak_threshold_bw: float = 1.5,
        peak_weight_power: float = 2.0,
        vertical_force_indices: List[int] = [1, 4],
    ) -> torch.Tensor:
        """
        Loss term that emphasizes high vertical GRF frames.

        Assumes force layout:
            [foot0_fx, foot0_fy, foot0_fz, foot1_fx, foot1_fy, foot1_fz]

        The actual squared error is still computed in the model's output space
        normalized if outputs are normalized. The high-force weights are computed
        from the unnormalized true vertical GRF in BW.
        """
        if output_force_tensor.shape != label_force_tensor.shape:
            raise ValueError(
                f'Output and label force tensors must have the same shape: '
                f'output shape = {output_force_tensor.shape}, label shape = {label_force_tensor.shape}')
        if len(output_force_tensor.shape) != 3:
            raise ValueError('Force tensors must be 3-dimensional')
        if output_force_tensor.shape[-1] != 6:
            raise ValueError('Force tensors must have final dimension 6')
        if label_contact_tensor.shape[-1] != 2:
            raise ValueError('Contact tensor must have final dimension 2')

        vertical_force_indices = torch.tensor(
            vertical_force_indices,
            device=output_force_tensor.device,
            dtype=torch.long)

        with torch.no_grad():
            true_contact_mask = (label_contact_tensor > 0.5).float()

            full_true_contact_mask = torch.cat((
                true_contact_mask[:, :, 0].unsqueeze(-1),
                true_contact_mask[:, :, 0].unsqueeze(-1),
                true_contact_mask[:, :, 0].unsqueeze(-1),
                true_contact_mask[:, :, 1].unsqueeze(-1),
                true_contact_mask[:, :, 1].unsqueeze(-1),
                true_contact_mask[:, :, 1].unsqueeze(-1),
            ), dim=-1)

            label_force_unnorm = (
                BaseLossEvaluator.reverse_normalization(
                    label_force_tensor,
                    train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['mean'],
                    train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['std'],
                    full_true_contact_mask
                )
                if normalize_outputs else label_force_tensor
            )

            # Unnormalized forces are N/kg, so divide by 9.81 to get BW.
            true_vgrf_bw = torch.clamp(
                label_force_unnorm[:, :, vertical_force_indices] / 9.81,
                min=0.0)

            peak_mask = (true_vgrf_bw >= peak_threshold_bw).float()

            peak_weights = peak_mask * (
                true_vgrf_bw / peak_threshold_bw
            ).pow(peak_weight_power)

            # Only apply each foot's vertical peak loss when that foot is truly in contact.
            peak_weights = peak_weights * true_contact_mask

            if batch_activity_type_weights is not None:
                peak_weights = peak_weights * batch_activity_type_weights.view(-1, 1, 1)

        vertical_sq_err = (
            output_force_tensor[:, :, vertical_force_indices]
            - label_force_tensor[:, :, vertical_force_indices]
        ) ** 2

        return (vertical_sq_err * peak_weights).sum() / peak_weights.sum().clamp_min(1.0)
        