import torch
from data.AddBiomechanicsDataset import AddBiomechanicsDataset, OutputDataKeys
from typing import Dict, List, Optional
import numpy as np
from numpy import ndarray
import wandb
import os
import argparse
from loss.BaseLossEvaluator import BaseLossEvaluator


class RegAndClassOffsetMinLossEvaluator(BaseLossEvaluator):
    # Possible additional loss and report metrics
    intermed_supervision_losses: Dict[str, List[torch.Tensor]]
    intermed_supervision_reported_metrics: Dict[str, List[float]]

    def __init__(self, dataset: AddBiomechanicsDataset, split: str):
        super().__init__(dataset, split)

        self.wandb_broken = False  # so training isn't stopped when wandb logging is broken

        if self.use_intermed_supervision:
            self.intermed_supervision_losses = {body_acc_key: [] for body_acc_key in self.dataset.body_acc_keys}
            self.intermed_supervision_reported_metrics = {body_acc_key: [] for body_acc_key in self.dataset.body_acc_keys}

    def __call__(self,
                 inputs: Dict[str, torch.Tensor],
                 outputs: Dict[str, torch.Tensor],
                 labels: Dict[str, torch.Tensor],
                 batch_subject_indices: List[int],
                 args: argparse.Namespace,
                 compute_report: bool = False,
                 log_reports_to_wandb: bool = False,
                 loss_term_weights: Dict[str, float] = {
                                                    'force_loss': 1.0,
                                                    'peak_grf_loss': 0.0,
                                                    'cop_loss': 1.0,
                                                    'moment_loss': 1.0,
                                                    'origin_moment_loss': 1.0,
                                                    'contact_loss': 1.0,
                                                    'force_offset_loss': 1.0,
                                                    'phys_consistency_loss': 1.0,
                                                    'tau_loss': 0.1,
                                                    'intermed_supervision_loss': 0.1
                                                },
                 batch_activity_type_weights: torch.Tensor = None,
                 analyze: bool = False,
                 plot_path_root: str = 'outputs/plots') -> torch.Tensor:

        ############################################################################
        # Step 1: Compute the loss
        ############################################################################
        total_loss = 0.0  # init

        # Get the CoP key depending on if predicting in body or root/world frame
        if OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME in outputs:
            cop_key = OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME
        else:
            cop_key = OutputDataKeys.GROUND_CONTACT_COPS

        # Mask the predicted contact loads by the predicted contact classification
        if loss_term_weights['contact_loss'] > 0:
            full_predicted_contact_mask = BaseLossEvaluator.make_full_contact_mask(outputs[OutputDataKeys.CONTACT])
            outputs[OutputDataKeys.GROUND_CONTACT_FORCES] = outputs[OutputDataKeys.GROUND_CONTACT_FORCES] * full_predicted_contact_mask
            outputs[OutputDataKeys.GROUND_CONTACT_TORQUES] = outputs[OutputDataKeys.GROUND_CONTACT_TORQUES] * full_predicted_contact_mask
            outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT] = outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT] * full_predicted_contact_mask
            outputs[cop_key] = outputs[cop_key] * full_predicted_contact_mask
            # Also get true contact mask (used for normalization)
            true_contact_mask = (labels[OutputDataKeys.CONTACT] > 0.5).float()
            full_true_contact_mask = torch.cat((true_contact_mask[:,:,0].unsqueeze(-1),
                                    true_contact_mask[:,:,0].unsqueeze(-1),
                                    true_contact_mask[:,:,0].unsqueeze(-1),
                                    true_contact_mask[:,:,1].unsqueeze(-1),
                                    true_contact_mask[:,:,1].unsqueeze(-1),
                                    true_contact_mask[:,:,1].unsqueeze(-1)), dim=-1)
        else:
            full_predicted_contact_mask = None


        # 1.1. Compute the force loss, as a single vector of length 3*N
        force_loss = loss_term_weights['force_loss'] * RegAndClassOffsetMinLossEvaluator.get_squared_diff_mean_vector(
            outputs[OutputDataKeys.GROUND_CONTACT_FORCES],
            labels[OutputDataKeys.GROUND_CONTACT_FORCES],
            batch_activity_type_weights
        )
        self.force_losses.append(force_loss)
        total_loss += torch.sum(force_loss[args.predict_grf_components])

        # 1.2. Compute the moment loss, as a single vector of length 3*N
        moment_loss = loss_term_weights['moment_loss'] * RegAndClassOffsetMinLossEvaluator.get_squared_diff_mean_vector(
            outputs[OutputDataKeys.GROUND_CONTACT_TORQUES],
            labels[OutputDataKeys.GROUND_CONTACT_TORQUES],
            batch_activity_type_weights
        )
        self.moment_losses.append(moment_loss)
        total_loss += torch.sum(moment_loss[args.predict_moment_components])

        # 1.3. Compute the loss for the origin moment, which is the torque part of the wrench. It is equal to CoP x GRF + GRM.
        origin_moment_loss = loss_term_weights['origin_moment_loss'] * RegAndClassOffsetMinLossEvaluator.get_squared_diff_mean_vector(
            outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT],
            labels[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT],
            batch_activity_type_weights
        )
        self.origin_moment_losses.append(origin_moment_loss)
        total_loss += torch.sum(origin_moment_loss[args.predict_moment_components])
        # 1.4. CoP loss is tricky, because when there is no force the CoP is meaningless, and so we want to ensure that
        # we only report CoP loss on the frames where there is a 5-10N force or more.
        with torch.no_grad():
            # Compute mask based on GRF in Newtons:
            grf_for_mask = RegAndClassOffsetMinLossEvaluator.reverse_normalization(labels[OutputDataKeys.GROUND_CONTACT_FORCES], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['mean'], 
                                                                          self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['std'], full_true_contact_mask) if self.normalize_outputs else labels[OutputDataKeys.GROUND_CONTACT_FORCES]
            masses = torch.tensor(
                    [self.dataset.all_data[int(idx)]["__meta__"]["mass"] for idx in batch_subject_indices],
                    dtype=grf_for_mask.dtype,
                    device=grf_for_mask.device
                    ).view(-1, 1, 1)  # broadcast to (batch, time, coords)
            grf_for_mask = grf_for_mask * masses
            cop_mask_tensor = RegAndClassOffsetMinLossEvaluator.get_mask_by_threes(
                grf_for_mask,
                threshold=10  # in Newtons
            )
        cop_loss = loss_term_weights['cop_loss'] * RegAndClassOffsetMinLossEvaluator.get_squared_diff_mean_vector(
            outputs[cop_key] * cop_mask_tensor,
            labels[cop_key] * cop_mask_tensor,
            batch_activity_type_weights
        )
        self.cop_losses.append(cop_loss)
        total_loss += torch.sum(cop_loss[args.predict_cop_components])

        # 1.5. Compute the contact classification loss
        if loss_term_weights['contact_loss'] > 0:
            contact_loss = loss_term_weights['contact_loss'] * self.compute_contact_class_loss(outputs[OutputDataKeys.CONTACT], labels[OutputDataKeys.CONTACT], batch_activity_type_weights)
            self.contact_losses.append(contact_loss)
            total_loss += torch.sum(contact_loss)
        else:
            contact_loss = None

        # 1.6. Compute the loss for the force vectors' offset from the CoP to CoM axis
        # Get the true CoP to the dynamics-pass CoM pos axis
        # if loss_term_weights['force_offset_loss'] > 0 or loss_term_weights['phys_consistency_loss'] > 0:
            
        #     num_frames = outputs[OutputDataKeys.GROUND_CONTACT_FORCES].shape[1]
        #     start_index = 0 if num_frames > 1 else -1
            
        #     cop_to_com_axis_true: torch.Tensor = torch.empty_like(labels[OutputDataKeys.GROUND_CONTACT_COPS]).to(self.device, non_blocking=True)
        #     cop_to_com_axis_true[:, :, 0:3] = inputs[InputDataKeys.COM_POS_KIN][:, start_index:, :] - labels[OutputDataKeys.GROUND_CONTACT_COPS][:, :, 0:3]
        #     cop_to_com_axis_true[:, :, 3:6] = inputs[InputDataKeys.COM_POS_KIN][:, start_index:, :] - labels[OutputDataKeys.GROUND_CONTACT_COPS][:, :, 3:6]
        
        #     # Get the pred CoP to the kinematics-pass CoM pos axis
        #     # For each batch and each time step, translate the pred CoP in body frame to be in the root or world frame accordingly
        #     if cop_key == OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME:
        #         num_batches = outputs[OutputDataKeys.GROUND_CONTACT_FORCES].shape[0]
        #         assert num_frames == outputs[OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME].shape[1]
                
        #         cop_target_frame_pred_tmp: torch.Tensor = torch.empty_like(outputs[OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME]).to(self.device, non_blocking=True)
        #         cop_body_frame_pred = outputs[OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME]

        #         for batch in range(num_batches):
        #             subject: nimble.biomechanics.SubjectOnDisk = self.dataset.subjects[batch_subject_indices[batch]]
        #             skel: nimble.dynamics.Skeleton = self.dataset.skeletons[batch_subject_indices[batch]]
        #             contact_indices: List[int] = [subject.getGroundForceBodies().index(body) if body in subject.getGroundForceBodies() else -1 for body in self.dataset.contact_bodies]

        #             for frame in range(num_frames):
        #                 pos_ix = -1 if num_frames == 1 else frame
        #                 skel.setPositions(inputs[InputDataKeys.POS][batch, pos_ix, :].to('cpu', non_blocking=True).numpy())
        #                 root_body: nimble.dynamics.BodyNode = skel.getRootBodyNode()
        #                 root_world_transform: nimble.math.Isometry3 = root_body.getWorldTransform()
        #                 root_world_transform: torch.Tensor = torch.from_numpy(root_world_transform.matrix()).float().to(self.device, non_blocking=True)
        #                 root_world_transform_inverse: torch.Tensor = torch.inverse(root_world_transform)
        #                 for i in range(len(self.dataset.contact_bodies)):
        #                     if contact_indices[i] >= 0:  # -1 is our sentinel value for not a valid contact body
        #                         foot_body: nimble.dynamics.BodyNode = skel.getBodyNode(self.dataset.contact_bodies[i])
        #                         world_transform: nimble.math.Isometry3 = foot_body.getWorldTransform()
        #                         world_transform: torch.Tensor = torch.from_numpy(world_transform.matrix()).float().to(self.device, non_blocking=True)
        #                         # First, transform to world frame
        #                         cop_body_frame_curr = cop_body_frame_pred[batch, frame, 3 * i:3 * i + 3]
        #                         cop_world_frame_curr = torch.matmul(world_transform, torch.cat([cop_body_frame_curr, torch.tensor([1.0], device=self.device)]))
        #                         if self.ref_frame == 'world':
        #                             cop_target_frame_pred_tmp[batch, frame, 3 * i:3 * i + 3] = cop_world_frame_curr[:3]
        #                         # Then, transform from world to root frame (if need in root frame)
        #                         if self.ref_frame == 'root':
        #                             cop_root_frame_curr = torch.matmul(root_world_transform_inverse, cop_world_frame_curr)
        #                             cop_target_frame_pred_tmp[batch, frame, 3 * i:3 * i + 3] = cop_root_frame_curr[:3]

        #         cop_target_frame_pred: torch.Tensor = cop_target_frame_pred_tmp.to(self.device, non_blocking=True)
            
        #     else:  # don't need to transform
        #         cop_target_frame_pred = outputs[OutputDataKeys.GROUND_CONTACT_COPS]
            
        #     cop_to_com_axis_pred: torch.Tensor = torch.empty_like(cop_target_frame_pred).to(self.device, non_blocking=True)
        #     cop_to_com_axis_pred[:, :, 0:3] = inputs[InputDataKeys.COM_POS_KIN][:, start_index:, :] - cop_target_frame_pred[:, :, 0:3]
        #     cop_to_com_axis_pred[:, :, 3:6] = inputs[InputDataKeys.COM_POS_KIN][:, start_index:, :] - cop_target_frame_pred[:, :, 3:6]
        #     assert cop_to_com_axis_true.size() == cop_to_com_axis_pred.size()

        # # Get predicted and true force to CoP-CoM axis offsets, and calculate the loss
        # if loss_term_weights['force_offset_loss'] > 0:
        #     force_offset_true: torch.Tensor = cop_to_com_axis_true - labels[OutputDataKeys.GROUND_CONTACT_FORCES]
        #     force_offset_pred: torch.Tensor = cop_to_com_axis_pred - outputs[OutputDataKeys.GROUND_CONTACT_FORCES]
        #     force_offset_loss = loss_term_weights['force_offset_loss'] * RegAndClassOffsetMinLossEvaluator.get_squared_diff_mean_vector(force_offset_pred, force_offset_true, batch_activity_type_weights)
        #     self.force_offset_losses.append(force_offset_loss)
        #     total_loss += torch.sum(force_offset_loss[args.predict_grf_components])
        # else:
        #     force_offset_loss = None

        # # 1.7. Enforce consistency between the force, CoP, and moment predictions, for each contact body.
        # if loss_term_weights['phys_consistency_loss'] > 0:
        #     r_body_rhs = torch.cross(cop_target_frame_pred[:, :, 0:3], outputs[OutputDataKeys.GROUND_CONTACT_FORCES][:, :, 0:3], dim=2) + outputs[OutputDataKeys.GROUND_CONTACT_TORQUES][:, :, 0:3]
        #     l_body_rhs = torch.cross(cop_target_frame_pred[:, :, 3:6], outputs[OutputDataKeys.GROUND_CONTACT_FORCES][:, :, 3:6], dim=2) + outputs[OutputDataKeys.GROUND_CONTACT_TORQUES][:, :, 3:6]
        #     both_rhs = torch.cat([r_body_rhs, l_body_rhs], dim=-1)
        #     phys_consistency_loss = loss_term_weights['phys_consistency_loss'] * RegAndClassOffsetMinLossEvaluator.get_squared_diff_mean_vector(outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT], both_rhs, batch_activity_type_weights)
        #     self.phys_consistency_losses.append(phys_consistency_loss)
        #     total_loss += torch.sum(phys_consistency_loss[args.predict_moment_components])
        # else: phys_consistency_loss = None
        force_offset_loss, phys_consistency_loss = None, None  # NOTE: can evaluate these loss terms again in future versions

        # 1.8. Compute the loss for joint torques
        if loss_term_weights['tau_loss'] > 0:
            tau_loss = loss_term_weights['tau_loss'] * RegAndClassOffsetMinLossEvaluator.get_squared_diff_mean_vector(outputs[OutputDataKeys.TAU], labels[OutputDataKeys.TAU], batch_activity_type_weights)
            self.tau_losses.append(tau_loss)
            total_loss += torch.sum(tau_loss)
        else: tau_loss = None

        # 1.9. Compute intermediate supervision losses if using
        if self.use_intermed_supervision:
            total_intermed_supervision_loss = [] # this aggregates over all the body accs for given batch
            for body_acc_key in self.dataset.body_acc_keys:
                body_acc_loss = RegAndClassOffsetMinLossEvaluator.get_squared_diff_mean_vector(
                                outputs[body_acc_key],
                                labels[body_acc_key],
                                batch_activity_type_weights)
                total_intermed_supervision_loss.append(body_acc_loss)
                self.intermed_supervision_losses[body_acc_key].append(body_acc_loss)
            total_intermed_supervision_loss = loss_term_weights['intermed_supervision_loss'] * torch.sum(torch.stack(total_intermed_supervision_loss), dim=0)
            total_loss += torch.sum(total_intermed_supervision_loss)
        else:
            total_intermed_supervision_loss = None

        # 1.10. Compute the peak vertical GRF loss, which prioritizes performance for capturing larger vertical GRFs
        if loss_term_weights.get('peak_grf_loss', 0.0) > 0:
            peak_grf_loss = loss_term_weights['peak_grf_loss'] * RegAndClassOffsetMinLossEvaluator.get_peak_grf_loss(
                outputs[OutputDataKeys.GROUND_CONTACT_FORCES],
                labels[OutputDataKeys.GROUND_CONTACT_FORCES],
                labels[OutputDataKeys.CONTACT],
                self.normalize_outputs,
                self.dataset.train_norm_stats,
                batch_activity_type_weights=batch_activity_type_weights,
                peak_threshold_bw=1.5,
                peak_weight_power=2.0,
            )
            self.peak_grf_losses.append(peak_grf_loss)
            total_loss += peak_grf_loss
        else:
            peak_grf_loss = None
        
        # 1.11. GET TOTAL LOSS: We allow the user to specify which axis of the force, moment, and origin moment vectors to use for computing
        # the loss. We do this by indexing into the loss vectors with the specified indices, and taking the sums (see sums above).
        self.losses.append(total_loss)

        ############################################################################
        # Step 2: Compute report data, if we are asked to do so
        ############################################################################
        tau_reported_metric = None
        perjoint_tau_reported_metric = None
        force_reported_metric = None
        force_reported_metric_x = None
        force_reported_metric_y = None
        force_reported_metric_z = None
        moment_reported_metric = None
        cop_reported_metric = None
        origin_moment_reported_metric = None
        com_acc_reported_metric = None
        contact_reported_metric = None
        tau_supervised_reported_metric = None
        intermed_supervision_reported_metrics_dict = None

        if compute_report:

            with torch.no_grad():
                # 2.1. Initialize paper-reported values we will send to wandb, if requested
                tau_reported_metric: Optional[float] = None
                perjoint_tau_reported_metric: Optional[ndarray] = None

                # 2.2. Compute the norm errors for the force, moment, CoP, and origin moment vectors
                force_pred = RegAndClassOffsetMinLossEvaluator.reverse_normalization(outputs[OutputDataKeys.GROUND_CONTACT_FORCES], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['mean'], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['std'], full_predicted_contact_mask) if self.normalize_outputs else outputs[OutputDataKeys.GROUND_CONTACT_FORCES]
                force_true = RegAndClassOffsetMinLossEvaluator.reverse_normalization(labels[OutputDataKeys.GROUND_CONTACT_FORCES], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['mean'], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_FORCES]['std'], full_true_contact_mask) if self.normalize_outputs else labels[OutputDataKeys.GROUND_CONTACT_FORCES]
                force_reported_metric: float = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                    force_pred,
                    force_true
                ).item()
                force_reported_metric_x: float = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                    torch.cat((force_pred[:, :, 0], force_pred[:, :, 3]), dim=-1).unsqueeze(-1),
                    torch.cat((force_true[:, :, 0], force_true[:, :, 3]), dim=-1).unsqueeze(-1),
                    vec_size=1
                ).item()
                force_reported_metric_y: float = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                    torch.cat((force_pred[:, :, 1], force_pred[:, :, 4]), dim=-1).unsqueeze(-1),
                    torch.cat((force_true[:, :, 1], force_true[:, :, 4]), dim=-1).unsqueeze(-1),
                    vec_size=1
                ).item()
                force_reported_metric_z: float = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                    torch.cat((force_pred[:, :, 2], force_pred[:, :, 5]), dim=-1).unsqueeze(-1),
                    torch.cat((force_true[:, :, 2], force_true[:, :, 5]), dim=-1).unsqueeze(-1),
                    vec_size=1
                ).item()
                moment_reported_metric: float = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                    RegAndClassOffsetMinLossEvaluator.reverse_normalization(outputs[OutputDataKeys.GROUND_CONTACT_TORQUES], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_TORQUES]['mean'], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_TORQUES]['std'], full_predicted_contact_mask) if self.normalize_outputs else outputs[OutputDataKeys.GROUND_CONTACT_TORQUES],
                    RegAndClassOffsetMinLossEvaluator.reverse_normalization(labels[OutputDataKeys.GROUND_CONTACT_TORQUES], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_TORQUES]['mean'], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_TORQUES]['std'], full_true_contact_mask) if self.normalize_outputs else labels[OutputDataKeys.GROUND_CONTACT_TORQUES]
                ).item()
                cop_reported_metric: float = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                    RegAndClassOffsetMinLossEvaluator.reverse_normalization(outputs[cop_key], self.dataset.train_norm_stats[cop_key]['mean'], self.dataset.train_norm_stats[cop_key]['std'], cop_mask_tensor) if self.normalize_outputs else outputs[cop_key] * cop_mask_tensor,
                    RegAndClassOffsetMinLossEvaluator.reverse_normalization(labels[cop_key], self.dataset.train_norm_stats[cop_key]['mean'], self.dataset.train_norm_stats[cop_key]['std'], cop_mask_tensor) if self.normalize_outputs else labels[cop_key] * cop_mask_tensor
                ).item()
                if self.normalize_outputs:
                    origin_moment_data_mean = np.hstack((self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_WRENCHES]['mean'][0:3], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_WRENCHES]['mean'][6:9]))
                    origin_moment_data_std = np.hstack((self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_WRENCHES]['std'][0:3], self.dataset.train_norm_stats[OutputDataKeys.GROUND_CONTACT_WRENCHES]['std'][6:9]))
                origin_moment_reported_metric: float = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                    RegAndClassOffsetMinLossEvaluator.reverse_normalization(outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT], origin_moment_data_mean, origin_moment_data_std, full_predicted_contact_mask) if self.normalize_outputs else outputs[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT],
                    RegAndClassOffsetMinLossEvaluator.reverse_normalization(labels[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT], origin_moment_data_mean, origin_moment_data_std, full_true_contact_mask) if self.normalize_outputs else labels[OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT]
                ).item()
                com_acc_reported_metric: float = RegAndClassOffsetMinLossEvaluator.get_com_acc_error(
                    force_pred,
                    force_true
                ).item()
                if loss_term_weights['contact_loss'] > 0:
                    contact_reported_metric: float = RegAndClassOffsetMinLossEvaluator.compute_f1_score(
                        outputs[OutputDataKeys.CONTACT],
                        labels[OutputDataKeys.CONTACT]
                    )
                else:
                    contact_reported_metric = None
                if loss_term_weights['tau_loss'] > 0:
                    tau_supervised_reported_metric: float = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                        RegAndClassOffsetMinLossEvaluator.reverse_normalization(outputs[OutputDataKeys.TAU], self.dataset.train_norm_stats[OutputDataKeys.TAU]['mean'], self.dataset.train_norm_stats[OutputDataKeys.TAU]['std']) if self.normalize_outputs else outputs[OutputDataKeys.TAU],
                        RegAndClassOffsetMinLossEvaluator.reverse_normalization(labels[OutputDataKeys.TAU], self.dataset.train_norm_stats[OutputDataKeys.TAU]['mean'], self.dataset.train_norm_stats[OutputDataKeys.TAU]['std']) if self.normalize_outputs else labels[OutputDataKeys.TAU],
                        vec_size=1  # essentially turns into MAE
                    ).item()
                else:
                    tau_supervised_reported_metric = None
                if self.use_intermed_supervision:
                    intermed_supervision_reported_metrics_dict = {}
                    for body_acc_key in self.dataset.body_acc_keys:
                        intermed_acc_reported_metric = RegAndClassOffsetMinLossEvaluator.get_mean_norm_error(
                                                        RegAndClassOffsetMinLossEvaluator.reverse_normalization(outputs[body_acc_key], self.dataset.train_norm_stats[body_acc_key]['mean'], self.dataset.train_norm_stats[body_acc_key]['std']) if self.normalize_outputs else outputs[body_acc_key],
                                                        RegAndClassOffsetMinLossEvaluator.reverse_normalization(labels[body_acc_key], self.dataset.train_norm_stats[body_acc_key]['mean'], self.dataset.train_norm_stats[body_acc_key]['std']) if self.normalize_outputs else labels[body_acc_key]
                                                        ).item()
                        self.intermed_supervision_reported_metrics[body_acc_key].append(intermed_acc_reported_metric)
                        intermed_supervision_reported_metrics_dict[body_acc_key] = intermed_acc_reported_metric
                else:
                    intermed_supervision_reported_metrics_dict = None
                
                # 2.4. Keep track of the reported metrics for reporting averages across the entire dev set
                self.force_reported_metrics.append(force_reported_metric)
                self.force_reported_metrics_x.append(force_reported_metric_x)
                self.force_reported_metrics_y.append(force_reported_metric_y)
                self.force_reported_metrics_z.append(force_reported_metric_z)
                self.moment_reported_metrics.append(moment_reported_metric)
                self.cop_reported_metrics.append(cop_reported_metric)
                self.origin_moment_reported_metrics.append(origin_moment_reported_metric)
                self.com_acc_reported_metrics.append(com_acc_reported_metric)
                if loss_term_weights['contact_loss'] > 0: self.contact_reported_metrics.append(contact_reported_metric)
                if loss_term_weights['tau_loss'] > 0: self.tau_supervised_reported_metrics.append(tau_supervised_reported_metric)
                # (stored intermed supervision metrics above)

        ############################################################################
        # Step 3: Log reports to wandb and plot results, if requested
        ############################################################################

        # 3.1. If requested, log the reports to Weights and Biases
        if log_reports_to_wandb:
            self.log_to_wandb(args,
                              force_loss,
                              peak_grf_loss,
                              cop_loss,
                              moment_loss,
                              origin_moment_loss,
                              contact_loss,
                              force_offset_loss,
                              phys_consistency_loss,
                              tau_loss,
                              total_intermed_supervision_loss,
                              total_loss,
                              force_reported_metric,
                              force_reported_metric_x,
                              force_reported_metric_y,
                              force_reported_metric_z,
                              cop_reported_metric,
                              moment_reported_metric,
                              com_acc_reported_metric,
                              origin_moment_reported_metric,
                              tau_reported_metric,
                              perjoint_tau_reported_metric,
                              contact_reported_metric,
                              tau_supervised_reported_metric,
                              intermed_supervision_reported_metrics_dict)

        return total_loss

    def log_to_wandb(self,
                     args: argparse.Namespace,
                     force_loss: torch.Tensor,
                     peak_grf_loss: Optional[torch.Tensor],
                     cop_loss: torch.Tensor,
                     moment_loss: torch.Tensor,
                     origin_moment_loss: torch.Tensor,
                     contact_loss: torch.Tensor,
                     force_offset_loss: torch.Tensor,
                     phys_consistency_loss: torch.Tensor,
                     tau_loss: torch.Tensor,
                     total_intermed_supervision_loss: torch.Tensor,
                     total_loss: torch.Tensor,
                     # IMPORTANT: THESE ARE NOT THE SAME AS THE LOSS VALUES ABOVE! These compute errors per vector pair
                     # as a simple norm, and take the mean of that. The above losses are squared errors, and are summed.
                     # If we were to then square-root the above losses, we would get higher values than the ones
                     # reported here:
                     force_reported_metric: Optional[float],
                     force_reported_metric_x: Optional[float],
                     force_reported_metric_y: Optional[float],
                     force_reported_metric_z: Optional[float],
                     cop_reported_metric: Optional[float],
                     moment_reported_metric: Optional[float],
                     com_acc_reported_metric: Optional[float],
                     origin_moment_reported_metric: Optional[float],
                     tau_reported_metric: Optional[float],
                     perjoint_tau_reported_metric: Optional[ndarray],
                     contact_reported_metric: Optional[float],
                     tau_supervised_reported_metric: Optional[float],
                     intermed_supervision_reported_metrics_dict: Dict[str, Optional[float]]):
        
        if self.wandb_broken: return

        report: Dict[str, float] = {
            **{f'{self.split}/force_rmse/{self.components[i]}': force_loss[i].item() ** 0.5 for i in
               args.predict_grf_components},
            **{f'{self.split}/cop_rmse/{self.components[i]}': cop_loss[i].item() ** 0.5 for i in
               args.predict_cop_components},
            **{f'{self.split}/moment_rmse/{self.components[i]}': moment_loss[i].item() ** 0.5 for i in
               args.predict_moment_components},
            **{f'{self.split}/origin_moment_rmse/{self.components[i]}': origin_moment_loss[i].item() ** 0.5 for i in
               args.predict_moment_components}, 
            f'{self.split}/loss': total_loss.item()
        }
        if contact_loss is not None:
            contact_report: Dict[str, float] = {f'{self.split}/contact_loss': contact_loss.item()}
            report = {**report, **contact_report}
        if force_offset_loss is not None:
            force_offset_report: Dict[str, float] = {**{f'{self.split}/force_offset_rmse/{self.components[i]}': force_offset_loss[i].item() ** 0.5 for i in
               args.predict_grf_components}}
            report = {**report, **force_offset_report}
        if phys_consistency_loss is not None:
            phys_consistency_report: Dict[str, float] = {**{f'{self.split}/phys_consistency_rmse/{self.components[i]}': phys_consistency_loss[i].item() ** 0.5 for i in 
               args.predict_moment_components}}
            report = {**report, **phys_consistency_report}
        if tau_loss is not None:
            tau_report: Dict[str,float] = {**{f'{self.split}/tau_loss_rmse/joint_{i}': tau_loss[i].item() ** 0.5 for i in 
               range(self.dataset.num_dofs)}}
            report = {**report, **tau_report}
        if total_intermed_supervision_loss is not None:
            intermed_supervision_report: Dict[str,float] = {**{f'{self.split}/intermed_supervision_rmse/{self.components[i]}': total_intermed_supervision_loss[i].item() ** 0.5 for i in
               range(total_intermed_supervision_loss.numel())}}
            report = {**report, **intermed_supervision_report}
        if peak_grf_loss is not None:
            report[f'{self.split}/peak_grf_loss'] = peak_grf_loss.item()

        if force_reported_metric is not None:
            report[f'{self.split}/reports/Force Avg Err (N per kg)'] = force_reported_metric
        if force_reported_metric_x is not None:
            report[f'{self.split}/reports/Force Avg Err in X Direction (N per kg)'] = force_reported_metric_x
        if force_reported_metric_y is not None:
            report[f'{self.split}/reports/Force Avg Err in Y Direction (N per kg)'] = force_reported_metric_y
        if force_reported_metric_z is not None:
            report[f'{self.split}/reports/Force Avg Err in Z Direction (N per kg)'] = force_reported_metric_z
        if cop_reported_metric is not None:
            report[f'{self.split}/reports/CoP Avg Err (m)'] = cop_reported_metric
        if moment_reported_metric is not None:
            report[f'{self.split}/reports/Moment Avg Err (Nm per kg)'] = moment_reported_metric
        if com_acc_reported_metric is not None:
            report[f'{self.split}/reports/COM Acc Avg Err (m per s^2)'] = com_acc_reported_metric
        if origin_moment_reported_metric is not None:
            report[f'{self.split}/reports/Origin Moment Avg Err (Nm per kg)'] = origin_moment_reported_metric
        if tau_reported_metric is not None:
            report[f'{self.split}/reports/Non-root Joint Torques (Inverse Dynamics) Avg Err (Nm per kg)'] = tau_reported_metric
        if perjoint_tau_reported_metric is not None:
            for dof in range(self.dataset.num_dofs):
                report[f'{self.split}/reports/Non-root Joint Torques (Inverse Dynamics) Avg Err (Nm per kg) for DOF {self.dof_names[dof]}'] = perjoint_tau_reported_metric[dof]
        if contact_reported_metric is not None:
            report[f'{self.split}/reports/Contact F1 Score'] = contact_reported_metric
        if tau_supervised_reported_metric is not None:
            report[f'{self.split}/reports/Supervised Joint Torques Avg Err (Nm per kg)'] = tau_supervised_reported_metric
        if intermed_supervision_reported_metrics_dict is not None:
            for body_acc_key in self.dataset.body_acc_keys:
                report[f'{self.split}/reports/{body_acc_key} Avg Err'] = intermed_supervision_reported_metrics_dict[body_acc_key]
        
        # print(report)
        try:
            wandb.log(report)
        except Exception as e:
            print(f"wandb.log failed on split={self.split}: {e}")
            self.wandb_broken = True

    def print_report(self,
                     args: Optional[argparse.Namespace] = None,
                     reset: bool = True,
                     log_to_wandb: bool = False,
                     outdir: str = '',
                     tuning: bool = False):

        force_reported_metric: Optional[float] = np.mean(self.force_reported_metrics) if len(self.force_reported_metrics) > 0 else None
        force_reported_metric_x: Optional[float] = np.mean(self.force_reported_metrics_x) if len(self.force_reported_metrics_x) > 0 else None
        force_reported_metric_y: Optional[float] = np.mean(self.force_reported_metrics_y) if len(self.force_reported_metrics_y) > 0 else None
        force_reported_metric_z: Optional[float] = np.mean(self.force_reported_metrics_z) if len(self.force_reported_metrics_z) > 0 else None
        moment_reported_metric: Optional[float] = np.mean(self.moment_reported_metrics) if len(self.moment_reported_metrics) > 0 else None
        cop_reported_metric: Optional[float] = np.mean(self.cop_reported_metrics) if len(self.cop_reported_metrics) > 0 else None
        origin_moment_reported_metric: Optional[float] = np.mean(self.origin_moment_reported_metrics) if len(self.origin_moment_reported_metrics) > 0 else None
        tau_reported_metric: Optional[float] = np.mean(self.tau_reported_metrics) if len(self.tau_reported_metrics) > 0 else None
        if len(self.perjoint_tau_reported_metrics) > 0:
            perjoint_tau_reported_metric: Optional[ndarray] = np.stack(self.perjoint_tau_reported_metrics, axis=0)  # shape: num samples in dataset, num dofs
            perjoint_tau_reported_metric: Optional[ndarray] = np.mean(perjoint_tau_reported_metric, axis=0)  # avg over all sample
        else:
            perjoint_tau_reported_metric = None
        com_acc_reported_metric: Optional[float] = np.mean(self.com_acc_reported_metrics) if len(self.com_acc_reported_metrics) > 0 else None
        contact_reported_metric: Optional[float] = np.mean(self.contact_reported_metrics) if len(self.contact_reported_metrics) > 0 else None
        tau_supervised_reported_metric: Optional[float] = np.mean(self.tau_supervised_reported_metrics) if len(self.tau_supervised_reported_metrics) > 0 else None
        if self.use_intermed_supervision:
            avg_intermed_supervision_metrics = {}
            for body_acc_key in self.dataset.body_acc_keys:
                avg_intermed_supervision_metrics[body_acc_key] = np.mean(self.intermed_supervision_reported_metrics[body_acc_key])
        else:
            avg_intermed_supervision_metrics = None

        if log_to_wandb and len(self.force_losses) > 0:
            assert(args is not None)
            aggregate_force_loss = torch.mean(torch.vstack(self.force_losses), dim=0)
            aggregate_cop_loss = torch.mean(torch.vstack(self.cop_losses), dim=0)
            aggregate_moment_loss = torch.mean(torch.vstack(self.moment_losses), dim=0)
            aggregate_origin_moment_loss = torch.mean(torch.vstack(self.origin_moment_losses), dim=0)
            if len(self.contact_losses) > 0:
                aggregate_contact_loss = torch.mean(torch.vstack(self.contact_losses), dim=0)
            else: aggregate_contact_loss = None
            if len(self.force_offset_losses) > 0:
                aggregate_force_offset_loss = torch.mean(torch.vstack(self.force_offset_losses), dim=0)
            else: aggregate_force_offset_loss = None
            if len(self.phys_consistency_losses) > 0:
                aggregate_phys_consistency_loss = torch.mean(torch.vstack(self.phys_consistency_losses), dim=0)
            else: aggregate_phys_consistency_loss = None
            if len(self.tau_losses) > 0:
                aggregate_tau_loss = torch.mean(torch.vstack(self.tau_losses), dim=0)
            else: aggregate_tau_loss = None
            if self.use_intermed_supervision:
                intermed_supervision_tensors = [
                    torch.mean(torch.vstack(self.intermed_supervision_losses[key]), dim=0)
                    for key in self.dataset.body_acc_keys
                ]
                aggregate_intermed_supervision_loss = torch.mean(torch.stack(intermed_supervision_tensors), dim=0)
            else: aggregate_intermed_supervision_loss = None
            if len(self.peak_grf_losses) > 0:
                aggregate_peak_grf_loss = torch.stack(self.peak_grf_losses).mean()
            else:
                aggregate_peak_grf_loss = None
            
            aggregate_loss = torch.mean(torch.hstack(self.losses))
            
            self.log_to_wandb(args,
                              aggregate_force_loss,
                              aggregate_peak_grf_loss,
                              aggregate_cop_loss,
                              aggregate_moment_loss,
                              aggregate_origin_moment_loss,
                              aggregate_contact_loss,
                              aggregate_force_offset_loss,
                              aggregate_phys_consistency_loss,
                              aggregate_tau_loss,
                              aggregate_intermed_supervision_loss,
                              aggregate_loss,
                              force_reported_metric,
                              force_reported_metric_x,
                              force_reported_metric_y,
                              force_reported_metric_z,
                              cop_reported_metric,
                              moment_reported_metric,
                              com_acc_reported_metric,
                              origin_moment_reported_metric,
                              tau_reported_metric,
                              perjoint_tau_reported_metric,
                              contact_reported_metric,
                              tau_supervised_reported_metric,
                              avg_intermed_supervision_metrics)

        if force_reported_metric is not None and not tuning:
            print(f'\tForce Avg Err: {force_reported_metric} N / kg ({np.round((force_reported_metric/9.81)*100, 2)} %BW)')
            print(f'\tForce Avg Err in X Direction: {force_reported_metric_x} N / kg ({np.round((force_reported_metric_x/9.81)*100, 2)} %BW)')
            print(f'\tForce Avg Err in Y Direction: {force_reported_metric_y} N / kg ({np.round((force_reported_metric_y/9.81)*100, 2)} %BW)')
            print(f'\tForce Avg Err in Z Direction: {force_reported_metric_z} N / kg ({np.round((force_reported_metric_z/9.81)*100, 2)} %BW)')
            print(f'\tCOM Acc Avg Err: {com_acc_reported_metric} m / s^2')
            print(f'\tCoP Avg Err: {cop_reported_metric} m')
            print(f'\tMoment Avg Err: {moment_reported_metric} Nm / kg')
            print(f'\tOrigin Moment Avg Err: {origin_moment_reported_metric} Nm / kg')   
            print(f'\tNon-root Joint Torques (Inverse Dynamics) Avg Err: {tau_reported_metric} Nm / kg')
            if perjoint_tau_reported_metric is not None: 
                for dof in range(self.dataset.num_dofs):
                    print(f'\tNon-root Joint Torques (Inverse Dynamics) Avg Err for joint {self.dof_names[dof]}: {perjoint_tau_reported_metric[dof]} Nm / kg')
            else:
                print(f'\tNon-root Joint Torques (Inverse Dynamics) Avg Err for joint: cannot compute because is None')
            print(f'\tContact F1 Score: {contact_reported_metric}')
            print(f'\tSupervised Joint Torques Avg Err: {tau_supervised_reported_metric} Nm / kg')
            if self.use_intermed_supervision:
                for body_acc_key in self.dataset.body_acc_keys:
                    print(f'\t{body_acc_key} Acc Avg Err: {avg_intermed_supervision_metrics[body_acc_key]} m/s^2') 

            if len(outdir) > 0:  # print to file
                os.makedirs(os.path.dirname(outdir), exist_ok=True)
                with open(outdir, 'w') as file:
                    file.write(f'\tForce Avg Err: {force_reported_metric} N / kg ({np.round((force_reported_metric/9.81)*100, 2)} %BW)\n')
                    file.write(f'\tForce Avg Err in X Direction: {force_reported_metric_x} N / kg ({np.round((force_reported_metric_x/9.81)*100, 2)} %BW)\n')
                    file.write(f'\tForce Avg Err in Y Direction: {force_reported_metric_y} N / kg ({np.round((force_reported_metric_y/9.81)*100, 2)} %BW)\n')
                    file.write(f'\tForce Avg Err in Z Direction: {force_reported_metric_z} N / kg ({np.round((force_reported_metric_z/9.81)*100, 2)} %BW)\n')
                    file.write(f'\tCOM Acc Avg Err: {com_acc_reported_metric} m / s^2\n')
                    file.write(f'\tCoP Avg Err: {cop_reported_metric} m\n')
                    file.write(f'\tMoment Avg Err: {moment_reported_metric} Nm / kg\n')
                    file.write(f'\tOrigin Moment Avg Err: {origin_moment_reported_metric} Nm / kg\n')
                    file.write(f'\tNon-root Joint Torques (Inverse Dynamics) Avg Err: {tau_reported_metric} Nm / kg\n')
                    for dof in range(self.dataset.num_dofs):
                        file.write(f'\tNon-root Joint Torques (Inverse Dynamics) Avg Err for joint {self.dof_names[dof]}: {perjoint_tau_reported_metric[dof]} Nm / kg\n')
                    file.write(f'\tContact F1 Score: {contact_reported_metric}\n')
                    file.write(f'\tSupervised Joint Torques Avg Err: {tau_supervised_reported_metric} Nm / kg\n')
                    if self.use_intermed_supervision:
                        for body_acc_key in self.dataset.body_acc_keys:
                            file.write(f'\t{body_acc_key} Acc Avg Err: {avg_intermed_supervision_metrics[body_acc_key]} m/s^2\n')  


        # Reset
        if reset:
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
            if self.use_intermed_supervision: self.intermed_supervision_losses = {key: [] for key in self.dataset.body_acc_keys}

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
            if self.use_intermed_supervision: self.intermed_supervision_reported_metrics = {key: [] for key in self.dataset.body_acc_keys}
