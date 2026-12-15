import torch
import torch.nn as nn
from torch_geometric_temporal.nn.attention import AAGCN
from typing import Dict, List
from data.AddBiomechanicsDataset import InputDataKeys, OutputDataKeys, SkeletonNames


class GNNRegAndClass(nn.Module):
    def __init__(self,
                 hidden_dims: List[int],
                 output_data_format: str,
                 device: str = 'cpu',
                 dropout_prob: float = 0.0,
                 std_input_size: int = 64,
                 gnn_adaptive: bool = False,
                 com_physics_as_inputs: bool = False,
                 wbam_as_inputs: bool = False,
                 zmp_as_inputs: bool = False,
                 constrain_cop: bool = True,
                 cop_frame: str = 'ref_frame',
                 predict_contact: bool = True,
                 ik_dofs_to_remove: List[str] = ["pelvis_"],
                 ik_types_to_use: List[str] = ["pos"],
                 use_intermed_supervision: bool = False,
                 gnn_add_lstm: bool = False
                 ):
        super(GNNRegAndClass, self).__init__()
        self.device = device
        self.output_data_format = output_data_format
        self.com_physics_as_inputs = com_physics_as_inputs
        self.wbam_as_inputs = wbam_as_inputs
        self.zmp_as_inputs = zmp_as_inputs
        self.constrain_cop = constrain_cop
        self.cop_frame = cop_frame
        self.predict_contact = predict_contact
        self.ik_dofs_to_remove = ik_dofs_to_remove
        self.ik_types_to_use = ik_types_to_use
        self.use_intermed_supervision = use_intermed_supervision
        self.add_lstm = gnn_add_lstm

        # Remove some DoFs from IK features
        self.keep_dof_indices = [i for i, dof in enumerate(SkeletonNames.DOF_NAMES)
                                if not any(dof_substr in dof for dof_substr in ik_dofs_to_remove)]
        print(f"{self.keep_dof_indices=}")

        # Set up body nodes
        self.body_nodes = SkeletonNames.BODY_NAMES  # NOTE: these have 1:1 mapping with JOINT_NAMES
        self.node_to_idx = {name: i for i, name in enumerate(self.body_nodes)}
        self.edge_index = self.get_edge_indices().to(self.device)
        self.num_nodes = len(self.body_nodes)

        self.node_input_mlps = nn.ModuleDict()

        for node in self.body_nodes:
            feat_dim = self.get_node_feat_dim(node)
            self.node_input_mlps[node] = nn.Sequential(
                nn.Linear(feat_dim, std_input_size),
                nn.ReLU())
        
        contact_output_size = 1 if self.predict_contact else 0
        output_size = 12 + contact_output_size  # 12 regression + 1 contact per foot
        
        self.gnn_layers = nn.ModuleList()
        in_ch = std_input_size
        for i, h in enumerate(hidden_dims):
            self.gnn_layers.append(
                AAGCN(
                    in_channels=in_ch,
                    out_channels=h,
                    edge_index=self.edge_index,
                    num_nodes=self.num_nodes,
                    adaptive=gnn_adaptive,
                    stride=1
                )
            )
            in_ch = h
            
            if i < len(hidden_dims) - 1:
                self.gnn_layers.append(nn.Dropout(p=dropout_prob))

        if self.add_lstm:
            # LSTM will see a *global pooled* sequence of GNN features: [B, T, H_gnn]
            self.lstm_hidden_size = hidden_dims[-1]
            self.lstm = nn.LSTM(
                input_size=hidden_dims[-1],     # H_gnn
                hidden_size=self.lstm_hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=False,
                dtype=torch.float32,
                device=device,
            )
            # Static node weights for pooling over nodes -> global sequence
            self.node_importance = nn.Parameter(
                torch.zeros(self.num_nodes, dtype=torch.float32, device=device)
            )
            # Output layer sees [GNN node features || global LSTM features]
            self.output_in_feats = hidden_dims[-1] + self.lstm_hidden_size
        else:
            self.output_in_feats = hidden_dims[-1]
        
        self.output_layer = nn.Linear(self.output_in_feats, output_size)
        self.sigmoid = nn.Sigmoid()
        if self.use_intermed_supervision:
            self.intermed_output_layer = nn.Linear(hidden_dims[-1], 3)

    
    def get_edge_indices(self) -> torch.Tensor:
        edges = [
                ('pelvis', 'torso'),

                ('pelvis', 'femur_r'),
                ('femur_r', 'tibia_r'),
                ('tibia_r', 'talus_r'),
                ('talus_r', 'calcn_r'),
                ('calcn_r', 'toes_r'),
                
                ('pelvis', 'femur_l'),
                ('femur_l', 'tibia_l'),
                ('tibia_l', 'talus_l'),
                ('talus_l', 'calcn_l'),
                ('calcn_l', 'toes_l'),
                
                ('pelvis', 'calcn_r'),  # skip connections
                ('pelvis', 'calcn_l')
                ]

        edges_ixs = []
        for src, dst in edges:
            i, j = self.node_to_idx[src], self.node_to_idx[dst]
            edges_ixs.append((i, j))
            edges_ixs.append((j, i))  # bi-directional

        edge_index = torch.tensor(edges_ixs, dtype=torch.long).t().contiguous()

        return edge_index

    
    def get_node_feat_dim(self, node_name: str) -> int:
        """
        Simple look up corresponding to feats in 'extract_node_features'
        """
        dim = 0
        if node_name == "pelvis":
            dim += 4 * 3  # root kinematics features
            if self.com_physics_as_inputs:
                dim += 2 * 3
            if self.wbam_as_inputs:
                dim += 3
            if self.zmp_as_inputs:
                dim += 2 * 3
        
        else:
            dof_ixs = [SkeletonNames.DOF_NAMES.index(dof)
                    for dof in SkeletonNames.BODY_TO_DOFS[node_name]
                    if SkeletonNames.DOF_NAMES.index(dof) in self.keep_dof_indices
                    ]
            dim += len(dof_ixs) * len(self.ik_types_to_use)
            dim += 3  # joint center trajectory
            if "calcn" in node_name:
                dim += 2 * 3  # heel pos, vel
            if "toes" in node_name:
                dim += 2 * 3  # toe pos, vel
                if self.zmp_as_inputs:
                    dim += 3
  
        
        return dim

        
    def extract_node_features(self, input_dict: Dict[str, torch.Tensor], node_name: str) -> torch.Tensor:
        node_idx = self.node_to_idx[node_name]
        feats = []

        if node_name == "pelvis":  # NOTE: these already assume that pelvis IK feats are removed
            feats.extend([input_dict[InputDataKeys.ROOT_LINEAR_VEL],
                        input_dict[InputDataKeys.ROOT_ANGULAR_VEL],
                        input_dict[InputDataKeys.ROOT_LINEAR_ACC],
                        input_dict[InputDataKeys.ROOT_ANGULAR_ACC]])
            if self.com_physics_as_inputs:
                feats.extend([input_dict[InputDataKeys.COM_ACC_KIN],
                            input_dict[InputDataKeys.COM_POS_KIN]])
            if self.wbam_as_inputs:
                feats.append(input_dict[InputDataKeys.WHOLE_BODY_ANGULAR_MOMENTUM])
            if self.zmp_as_inputs:
                feats.extend([input_dict[InputDataKeys.F_ZMP],
                                 input_dict[InputDataKeys.M_ZMP]])
        else:
            # all rest of nodes have corresponding joint kinematics:
            dof_ixs = [SkeletonNames.DOF_NAMES.index(dof)
                    for dof in SkeletonNames.BODY_TO_DOFS[node_name]
                    if SkeletonNames.DOF_NAMES.index(dof) in self.keep_dof_indices
                    ]
            side_ix = 0 if "_r" in node_name else 1
            feats.extend([input_dict[ik_type][:, :, dof_ixs] for ik_type in self.ik_types_to_use])
            # all rest of nodes have corresponding joint center trajectories:
            feats.append(input_dict[InputDataKeys.JOINT_CENTERS][:, :, 3 * node_idx: 3 * node_idx + 3])

            if "calcn" in node_name:  # also add heel kinematic features
                feats.extend([input_dict[InputDataKeys.HEEL_POS][:, :, (side_ix*3):(side_ix*3+3)],
                              input_dict[InputDataKeys.HEEL_VEL][:, :, (side_ix*3):(side_ix*3+3)]])
            elif "toes" in node_name:  # also add toe kinematic features + R_zmp feature (if applicable)
                feats.extend([input_dict[InputDataKeys.TOES_POS][:, :, (side_ix*3):(side_ix*3+3)],
                              input_dict[InputDataKeys.TOES_VEL][:, :, (side_ix*3):(side_ix*3+3)]])
                if self.zmp_as_inputs:
                    feats.append(input_dict[InputDataKeys.R_ZMP])

        return torch.cat(feats, dim=-1)


    def forward(self, input_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Get sizes:
        #batch_size, num_timesteps = input_dict[InputDataKeys.POS].shape[:2]
        #num_body_nodes = len(self.body_nodes)

        # Project feats for each body node to standardized sizes:
        all_node_feats = []
        for node in self.body_nodes:
            raw_feat = self.extract_node_features(input_dict, node)  # [B, T, F_raw]
            projected_feat = self.node_input_mlps[node](raw_feat)    # [B, T, F_proj]
            all_node_feats.append(projected_feat)

        # More reshaping:
        x = torch.stack(all_node_feats, dim=2)  # [B, T, N, F]
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, F, T, N]
        
        for gnn in self.gnn_layers:
            x = gnn(x) # [B, hidden, T, N]
        
        x = x.permute(0, 2, 3, 1).contiguous()  # [B, T, N, hidden]
        B, T, N, H = x.shape
        x_gnn = x

        if self.add_lstm:
            # --- 1) Static node-weighted pooling over nodes -> global sequence ---
            # node_importance: [N] -> softmax to get weights over nodes
            weights = torch.softmax(self.node_importance, dim=0)       # [N]
            h_global = (x_gnn * weights.view(1, 1, N, 1)).sum(dim=2)   # [B, T, H]

            # --- 2) LSTM over global sequence ---
            h_lstm, _ = self.lstm(h_global)                            # [B, T, H_lstm]

            # --- 3) Broadcast global temporal context back to nodes & fuse ---
            h_lstm_expanded = h_lstm.unsqueeze(2).expand(-1, -1, N, -1)  # [B, T, N, H_lstm]
            x = torch.cat([x_gnn, h_lstm_expanded], dim=-1)              # [B, T, N, H + H_lstm]
        else:
            x = x_gnn

        if self.use_intermed_supervision:
            intermed_accs = self.intermed_output_layer(x_gnn)  # [B, T, N, 3]

        x = self.output_layer(x)
        
        if self.output_data_format == "last_frame":
            x = x[:, -1:, :, :]

        # Gather outputs:
        idx_r = self.node_to_idx['calcn_r']
        idx_l = self.node_to_idx['calcn_l']

        cops_r = x[:, :, idx_r, 0:3]  # all batch, all time, index for heel body node, and first three output features
        cops_l = x[:, :, idx_l, 0:3]
        forces_r = x[:, :, idx_r, 3:6]
        forces_l = x[:, :, idx_l, 3:6]
        torques_r = x[:, :, idx_r, 6:9]
        torques_l = x[:, :, idx_l, 6:9]
        origin_moments_r = x[:, :, idx_r, 9:12]
        origin_moments_l = x[:, :, idx_l, 9:12]
        
        if self.predict_contact:
            contact_r = self.sigmoid(x[:, :, idx_r, 12:13])
            contact_l = self.sigmoid(x[:, :, idx_l, 12:13])
            contacts = torch.concat([contact_r, contact_l], dim=-1)

        cops = torch.concat([cops_r, cops_l], dim=-1)
        forces = torch.concat([forces_r, forces_l], dim=-1)
        torques = torch.concat([torques_r, torques_l], dim=-1)
        origin_moments = torch.concat([origin_moments_r, origin_moments_l], dim=-1)
        
        if self.constrain_cop:
            # Constrain the CoP to be within a "box" around feet
            cops = torch.tanh(cops)
            scaling_factors = torch.tensor([0.125, 0.05, 0.10, 0.125, 0.05, 0.10], device=self.device).unsqueeze(0).unsqueeze(0)  # x, y, z for both feet; shape = (1, 1, 6)
            cops = cops * scaling_factors
            cops[:, :, 0] += 0.125
            cops[:, :, 3] += 0.125

        # Scale the forces, torques, and origin moments by the contact classification output
        if self.predict_contact:
            forces = forces * torch.cat((
                contact_r, contact_r, contact_r,
                contact_l, contact_l,contact_l
            ), dim=-1)
            torques = torques * torch.cat((
                contact_r, contact_r, contact_r,
                contact_l, contact_l,contact_l
            ), dim=-1)
            origin_moments = origin_moments * torch.cat((
                contact_r, contact_r, contact_r,
                contact_l, contact_l,contact_l
            ), dim=-1)

        # Break up the output into return dict:
        if self.cop_frame == 'body':
            cop_key = OutputDataKeys.GROUND_CONTACT_COPS_IN_BODY_FRAME
        elif self.cop_frame == 'ref_frame':
            cop_key = OutputDataKeys.GROUND_CONTACT_COPS
        output_dict = {
            cop_key: cops.contiguous(),
            OutputDataKeys.GROUND_CONTACT_FORCES: forces.contiguous(),
            OutputDataKeys.GROUND_CONTACT_TORQUES: torques.contiguous(),
            OutputDataKeys.GROUND_CONTACT_ORIGIN_MOMENT: origin_moments.contiguous(),
            }
        if self.predict_contact: 
             output_dict[OutputDataKeys.CONTACT] = contacts.contiguous()
        
        if self.use_intermed_supervision:
            for i, node_name in enumerate(self.body_nodes):
                key_name = node_name.upper() + "_ACC"
                if hasattr(OutputDataKeys, key_name):
                    output_dict[getattr(OutputDataKeys, key_name)] = intermed_accs[:, :, i, :]

        return output_dict
