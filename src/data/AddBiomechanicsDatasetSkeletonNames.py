from typing import Dict, List

class SkeletonNames:
    DOF_NAMES = ["pelvis_tilt", "pelvis_list", "pelvis_rotation",
                      "pelvis_tx", "pelvis_ty", "pelvis_tz",
                      "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
                      "knee_angle_r", "ankle_angle_r", "subtalar_angle_r", "mtp_angle_r",
                      "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
                      "knee_angle_l", "ankle_angle_l", "subtalar_angle_l", "mtp_angle_l",
                      "lumbar_extension", "lumbar_bending", "lumbar_rotation"]
    
    DOF_ALIASES = {"knee_angle_r": "knee_flexion_r",
                    "knee_angle_l": "knee_flexion_l",
                    "lumbar_extension": "flex_extension",
                    "lumbar_bending": "lat_bending",
                    "lumbar_rotation": "axial_rotation"}
    
    JOINT_NAMES = ['ground_pelvis', 'hip_r', 'walker_knee_r', 'ankle_r', 'subtalar_r', 'mtp_r', 
                        'hip_l', 'walker_knee_l', 'ankle_l', 'subtalar_l', 'mtp_l', 'back'] 
    
    JOINT_ALIASES = {"back": "torsojnt"}

    BODY_NAMES = ['pelvis', 'femur_r', 'tibia_r', 'talus_r', 'calcn_r', 'toes_r', 
                  'femur_l', 'tibia_l', 'talus_l', 'calcn_l', 'toes_l', 'torso']
    
    BODY_TO_DOFS: Dict[str, List[str]] = {'pelvis': ["pelvis_tilt", "pelvis_list", "pelvis_rotation",
                                                    "pelvis_tx", "pelvis_ty", "pelvis_tz"],
                                            'femur_r': ["hip_flexion_r", "hip_adduction_r", "hip_rotation_r"],
                                            'tibia_r': ["knee_angle_r"], 'talus_r': ["ankle_angle_r"], 'calcn_r': ["subtalar_angle_r"], 'toes_r': ["mtp_angle_r"],
                                            'femur_l': ["hip_flexion_l", "hip_adduction_l", "hip_rotation_l"],
                                            'tibia_l': ["knee_angle_l"], 'talus_l': ["ankle_angle_l"], 'calcn_l': ["subtalar_angle_l"], 'toes_l': ["mtp_angle_l"],
                                            'torso': ["lumbar_extension", "lumbar_bending", "lumbar_rotation"]}  # for SPL / graph models
    
    CONTACT_BODY_NAMES = ['calcn_r', 'calcn_l']  # given order for MSK model / data in AddBiomechanics dataset
    