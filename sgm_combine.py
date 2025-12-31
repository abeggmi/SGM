"""
Class to combine two disparity maps, CL and CR 

To combine the disparity maps the need to be rotated according to their prior rectification
to align. Afterwards we use a certan depth epsilon
"""
import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.io

class CombineDisparity:
    def __init__(self, config):
        """
          Combine Disparity Maps
        """
        self.rotate = config['combine']['rotate']
        self.type = config['combine']['type']
        self.epsilon_depth = config['combine']['epsilon_depth']
        self.calibration_file_path = config['general']['calibration_file_path']
        self.show_images = config['general']['show_images']
        self.output_folder_path = config['general']['output_folder_path']


    def run(self, left_disp_map, right_disp_map, left_conf_map, right_conf_map):

        conf_map = np.zeros(left_conf_map.shape)
        if (self.rotate==False):
            h = left_disp_map.shape[0]
            w =left_disp_map.shape[1]
            disp_combined = np.zeros((h,w))
            for m in range(h):
                for n in range(w):
                    if (left_disp_map[m,n]==0):
                        disp_combined[m,n]=right_disp_map[m,n]
                    elif(right_disp_map[m,n]==0):
                        disp_combined[m,n]=left_disp_map[m,n]
                    elif(abs(left_disp_map[m,n]-right_disp_map[m,n])<=1):
                        disp_combined[m,n]=(left_disp_map[m,n]+right_disp_map[m,n])/2
                    else:
                        disp_combined[m,n]=0
            if (self.show_images):
                fig = plt.figure()
                plt.imshow(disp_combined)
                plt.colorbar()
                plt.title('disparity combined')
                plt.show()
        elif(self.rotate==True):
            # Load calibration
            c = self.load_camera_params(self.calibration_file_path)

            # Disparity to 3D
            coords_01 = self.disp_to_3D(left_disp_map, c.f_01, c.b_01*1000, c.cx_01, c.cy_01)
            coords_12 = self.disp_to_3D(right_disp_map, c.f_12, c.b_12*1000, c.cx_12, c.cy_12)

            # rotate the right disparity map to the left disparity map
            coords_12_rot = np.matmul(c.R_CR_to_CL, coords_12)

            # Project rotated coordinates into image (center-left)
            depth_12_repr = self.reproject(coords_12_rot, c.f_01, c.cx_01, c.cy_01)

            # Merge depth
            depth_01 = coords_01[2,:].reshape(left_disp_map.shape)

            comb_mask = np.isfinite(depth_01) * np.isfinite(depth_12_repr)
    
            depth_01[np.isnan(depth_01)] = 0
            depth_12_repr[np.isnan(depth_12_repr)] = 0

            # filename = 'CL_depth.mat'
            # scipy.io.savemat(os.path.join(self.output_folder_path,filename),{'CL_depth':depth_01})
            # filename = 'CR_depth.mat'
            # scipy.io.savemat(os.path.join(self.output_folder_path,filename),{'CR_depth':depth_12_repr})
            counter = 0;
            if (self.type=="mean"):
                comb = depth_01 + depth_12_repr
                conf_map = left_conf_map+right_conf_map

                comb[comb_mask] /= 2
                conf_map[comb_mask]/=2


            elif(self.type=="depth_check"):
                h = left_disp_map.shape[0]
                w =left_disp_map.shape[1]
                comb = depth_01 + depth_12_repr
                conf_map = left_conf_map+right_conf_map
                for m in range(h):
                    for n in range(w):
                        if (comb_mask[m,n]):
                            if (abs(depth_01[m,n]-depth_12_repr[m,n])<=self.epsilon_depth):

                                comb[m,n]=(left_conf_map[m,n]*depth_01[m,n]+right_conf_map[m,n]*depth_12_repr[m,n])/(left_conf_map[m,n]+right_conf_map[m,n])
                                conf_map[m,n]=(left_conf_map[m,n]+right_conf_map[m,n])/2
                                # conf_map[m,n]=1-abs(depth_01[m,n]-depth_12_repr[m,n])/self.epsilon_depth
                                counter+=1;
                            else:
                                comb[m,n]=0 
                                conf_map[m,n]=0

            # idx = np.where(comb_mask==True)
            # idx = np.asarray(idx)
            # print('pixels to pass combine check:  ',counter/idx.shape[1]*100 )
            # filename = 'combo_depth.mat'
            # scipy.io.savemat(os.path.join(self.output_folder_path,filename),{'combo_depth':comb})

            disp_combined = c.f_01*c.b_01*1000/(comb)
            disp_combined[np.isnan(disp_combined)] = 0

            if (self.show_images):
                fig = plt.figure()
                plt.subplot(121)
                plt.imshow(comb)
                plt.colorbar()
                plt.title('dept in mm')
                plt.subplot(122)
                plt.imshow(disp_combined)
                plt.colorbar()
                plt.title('disp')
                plt.show()

        return disp_combined, conf_map
        

    def load_camera_params(self, calibration_file_path):
        params = yaml.load(open(calibration_file_path, 'r'), Loader=yaml.FullLoader)

        # Intrinsics
        cam0_intrinsics = params['sensors']['cam0']['intrinsics']['parameters']
        cam1_intrinsics = params['sensors']['cam1']['intrinsics']['parameters']
        cam2_intrinsics = params['sensors']['cam2']['intrinsics']['parameters']

        K0 = np.asarray([[cam0_intrinsics['fx'], 0, cam0_intrinsics['cx']],
                        [0, cam0_intrinsics['fy'], cam0_intrinsics['cy']],
                        [0, 0, 1]])
        K1 = np.asarray([[cam1_intrinsics['fx'], 0, cam1_intrinsics['cx']],
                        [0, cam1_intrinsics['fy'], cam1_intrinsics['cy']],
                        [0, 0, 1]])
        K2 = np.asarray([[cam2_intrinsics['fx'], 0, cam2_intrinsics['cx']],
                        [0, cam2_intrinsics['fy'], cam2_intrinsics['cy']],
                        [0, 0, 1]])
        D0 = np.asarray([cam0_intrinsics['k1'],
                        cam0_intrinsics['k2'],
                        cam0_intrinsics['k3'],
                        cam0_intrinsics['k4']])
        D1 = np.asarray([cam1_intrinsics['k1'],
                        cam1_intrinsics['k2'],
                        cam1_intrinsics['k3'],
                        cam1_intrinsics['k4']])
        D2 = np.asarray([cam2_intrinsics['k1'],
                        cam2_intrinsics['k2'],
                        cam2_intrinsics['k3'],
                        cam2_intrinsics['k4']])

        img_size = tuple(cam1_intrinsics['image_size'])

        K0_undist = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K0,D0,img_size,np.eye(3))
        K1_undist = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K1,D1,img_size,np.eye(3))
        K2_undist = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K2,D2,img_size,np.eye(3))


        # Extrinsics
        cam0_extrinsics = params['sensors']['cam0']['extrinsics']
        cam1_extrinsics = params['sensors']['cam1']['extrinsics']
        cam2_extrinsics = params['sensors']['cam2']['extrinsics']

        R01 = (cv2.Rodrigues(np.array(cam1_extrinsics['axis_angle']))[0]
            @ cv2.Rodrigues(np.array(cam0_extrinsics['axis_angle']))[0].T)
        T01 = cam1_extrinsics['translation'] - R01 @ cam0_extrinsics['translation']

        R10 = (cv2.Rodrigues(np.array(cam0_extrinsics['axis_angle']))[0]
            @ cv2.Rodrigues(np.array(cam1_extrinsics['axis_angle']))[0].T)
        T10 = cam0_extrinsics['translation'] - R10 @ cam1_extrinsics['translation']

        R12 = (cv2.Rodrigues(np.array(cam2_extrinsics['axis_angle']))[0]
            @ cv2.Rodrigues(np.array(cam1_extrinsics['axis_angle']))[0].T)
        T12 = cam2_extrinsics['translation'] - R12 @ cam1_extrinsics['translation']

        R21 = (cv2.Rodrigues(np.array(cam1_extrinsics['axis_angle']))[0]
            @ cv2.Rodrigues(np.array(cam2_extrinsics['axis_angle']))[0].T)
        T21 = cam1_extrinsics['translation'] - R21 @ cam2_extrinsics['translation']

        # Rectification (Left & Center)
        # R0r0 = rotation from 0 (cam. 0) to r0 (rect. cam. 0)
        R0r0, R1r1_CL, P0, P1_CL, Q01 = cv2.fisheye.stereoRectify(K0, D0, K1, D1, img_size, R01, T01,
                                                    flags=cv2.CALIB_ZERO_DISPARITY)
        map_L = cv2.fisheye.initUndistortRectifyMap(K0, D0, R0r0, P0, img_size, cv2.CV_32FC1)
        map_CL = cv2.fisheye.initUndistortRectifyMap(K1, D1, R1r1_CL, P1_CL, img_size, cv2.CV_32FC1)

        # Rectification (Center & Right)
        R1r1_CR, R2r2, P1_CR, P2, Q12 = cv2.fisheye.stereoRectify(K1, D1, K2, D2, img_size, R12, T12,
                                                    flags=cv2.CALIB_ZERO_DISPARITY)
        map_CR = cv2.fisheye.initUndistortRectifyMap(K1, D2, R1r1_CR, P1_CR, img_size, cv2.CV_32FC1)
        map_R = cv2.fisheye.initUndistortRectifyMap(K2, D2, R2r2, P2, img_size, cv2.CV_32FC1)

        # Rotation from rectified center camera (CR) to rectified center camera (CL)
        R_CR_to_CL = np.matmul(R1r1_CL, R1r1_CR.T)


        class Params:
            pass
        calib = Params()
        calib.R_CR_to_CL = R_CR_to_CL
        
        calib.f_01 = Q01[2,3] / 2
        calib.b_01 = 1 / Q01[3,2]
        calib.cx_01 = Q01[0,3] / 2
        calib.cy_01 = Q01[1,3] / 2

        calib.f_12 = Q12[2,3] / 2
        calib.b_12 = 1 / Q12[3,2]
        calib.cx_12 = Q12[0,3] / 2
        calib.cy_12 = Q12[1,3] / 2
        return calib

    def disp_to_3D(self,disp, f, b, cx, cy):
        img_size = disp.shape[0]
        u, v = np.meshgrid(np.arange(img_size), np.arange(img_size))
        disp[disp == 0] = np.nan
        Z_01 = f * b / disp
        X_01 = (u + cx) * Z_01 / f
        Y_01 = (v + cy) * Z_01 / f
        return np.vstack((X_01.flatten(), Y_01.flatten(), Z_01.flatten()))

    
    def reproject(self,coords, f, cx, cy):
        img_size = np.sqrt(coords.shape[1]).astype(np.uint16)
        u = (coords[0,:] * f / coords[2,:] - cx).reshape(img_size, img_size)
        v = (coords[1,:] * f / coords[2,:] - cy).reshape(img_size, img_size)

        # invert mapping
        u_inv, v_inv = self.invert_maps(u, v)
        Z_12_proj = cv2.remap(coords[2,:].reshape(img_size, img_size), u_inv.astype(np.float32), v_inv.astype(np.float32), cv2.INTER_LINEAR)
        return Z_12_proj

    def invert_maps(self,map_x, map_y):
        assert(map_x.shape == map_y.shape)
        map_x[np.isnan(map_x)] = 0
        map_y[np.isnan(map_y)] = 0
        rows = map_x.shape[0]
        cols = map_x.shape[1]
        m_x = np.ones(map_x.shape, dtype=map_x.dtype) * -1
        m_y = np.ones(map_y.shape, dtype=map_y.dtype) * -1
        for i in range(rows):
            for j in range(cols):
                i_ = round(map_y[i, j])
                j_ = round(map_x[i, j])
                if 0 <= i_ < rows and 0 <= j_ < cols:
                    m_x[i_, j_] = j
                    m_y[i_, j_] = i
        return m_x, m_y

