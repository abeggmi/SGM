from sgm_opencl import SGM
import toml
import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
import pyopencl as cl
import os
import imageio
from sgm_combine import CombineDisparity
import scipy.io
# from HighConfPoints.imresize import imresize

def match2mode():
    
    # if kitti dataset is used take config_street.toml and nr_of_imgs_per_match = 2
    # if teeth example should be used take config_teeth.toml and nr_of_imgs_per_match=3

    config_name = "config_street.toml"
    nr_of_imgs_per_match = 2

    # config_name = "config_teeth.toml"
    # nr_of_imgs_per_match = 3


    config = toml.load(config_name)
    
   
    # nr_of_imgs_per_match = 2#config['general']['slam_images']
    img_list = sorted(os.listdir(config['general']['folder_path']))
    nr_of_evaluations = len(img_list)//nr_of_imgs_per_match

    left_path =  os.path.join(config['general']['folder_path'],img_list[0])
    left = cv2.imread(left_path)

    save_files = False
    save_path = config['general']['output_folder_path']

    width = np.uint32(left.shape[1])
    height = np.uint32(left.shape[0])

    # cut images to width and height that are multiple of 4
    print("height before: ", height)

    sgm = SGM(config_name,width,height)  

    runtime_values = np.zeros(nr_of_evaluations)

    
    raw_image = np.random.rand(height,width,3)
    disparity_map = np.random.rand(height,width)*255
    fig, axes = plt.subplots(2, 1)
    ax1,ax2 = axes

    img1 = ax1.imshow(raw_image,cmap=None)
    ax1.set_title("Raw Image")

    img2 = ax2.imshow(disparity_map, vmin = config['general']['min_disp'], vmax = config['general']['min_disp']+config['general']['nr_of_disparities'])
    runtime_string = ""
    title2 = ax2.set_title(runtime_string)

    

    for i in range(0,nr_of_evaluations-1):
        # print(str(i)+' of ' + str(nr_of_evaluations))
        left_path = os.path.join(config['general']['folder_path'],img_list[nr_of_imgs_per_match*i])
        # left_path = os.path.join(folder_path_left,img_list[i])
        # middle_path = os.path.join(config['general']['folder_path'],img_list[nr_of_imgs_per_match*i+1])
        right_path = os.path.join(config['general']['folder_path'],img_list[nr_of_imgs_per_match*i+1])
        # right_path = os.path.join(folder_path_right,img_list_right[i])
        

        left = cv2.imread(left_path)
        # middle = cv2.imread(middle_path)
        right = cv2.imread(right_path)
        left = cv2.cvtColor(left,cv2.COLOR_BGR2RGB)
        # middle = cv2.cvtColor(middle,cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(right,cv2.COLOR_BGR2RGB)
        left = np.float32(left)
        # middle = np.float32(middle)
        right = np.float32(right)
        
        # left = np.ascontiguousarray(np.float32(imresize(left,1/2)))
        # right = np.ascontiguousarray(np.float32(imresize(right,1/2)))

        start = time.time()
        # left_disp, middle_left_disp=sgm.match(left, middle)
        # middle_right_disp, right_disp=sgm.match(middle, right)
        # middle_disp = combine_disparisty(middle_left_disp, middle_right_disp)
        left_disp, right_disp= sgm.match(left, right)
        stop = time.time()

        runtime_string = "sgm execution time: " + str(np.round((stop-start)*1000)) + "[msec] " + str(np.round(1/(stop-start))) + "[FPS]"
        # runtime_string = ""
        runtime_values[i]=np.round((stop-start)*1000)
        img1.set_data(right.astype(np.uint8))
        img2.set_data(np.float32(right_disp)/16)
        title2.set_text(runtime_string)
        plt.pause(0.001)




        # axs[0].imshow(right.astype(np.uint8))
        # axs[0].set_title('Right Image')
        # axs[1].imshow(right_disp, cmap='gray')
        # axs[1].set_title(runtime_string)
        # plt.tight_layout()
        # plt.draw()
        # plt.pause(0.001)
        # plt.clf()
        # plt.imshow(right_disp)
        # plt.title(runtime_string)
        # plt.draw()
        # plt.pause(0.001)
        # plt.clf()
        # if (config['high_conf_points']['use_high_conf_points']):
        #     filename_scores = img_list[nr_of_imgs_per_match*i+1][0:-4]+'_scores.mat'
        #     filename_disp_high_conf = img_list[nr_of_imgs_per_match*i+1][0:-4]+'_disp_high_conf.mat'
        #     # scipy.io.savemat(save_path_mat+'/'+ filename_scores,{"scores": scores})
        #     # scipy.io.savemat(save_path_mat+'/'+ filename_disp_high_conf,{"disp_high_conf": disp_high_conf})
        # if save_files:
        #     # head_tail = os.path.split(left_path)
        #     # cv2.imwrite(save_path+'/'+head_tail[-1],np.uint16(left_disp))
        #     head_tail = os.path.split(right_path)
        #     cv2.imwrite(save_path+'/'+head_tail[-1],np.uint16(right_disp))
           
    print("mean runtime value: ", np.mean(runtime_values))
    print("std runtime value: ", np.std(runtime_values))
    print("release  buffers:")
    sgm.release_buffers()


    fig = plt.figure()
    plt.plot(runtime_values)
    plt.xlabel('nr of match')
    plt.ylabel('runtime [ms]')
    plt.title("development of runtime per match")
    # plt.show()

    mean_runtime = np.mean(runtime_values)
    std_runtime = np.std(runtime_values)


    fig = plt.figure()
    plt.hist(runtime_values)
    plt.title('histogram of runtime, mean: ' + str(mean_runtime) +' std: '+str(std_runtime))
    # plt.show()
    


if __name__ == '__main__':
    match2mode()
    # combine_experiment()
    #match2mode_Monkaa()
    # match2mode_compare_4to8_path()
    # frames = []
    # for t in range(389):
    #     image = imageio.v2.imread(f'./img_kitti/img_{t}.png')
    #     frames.append(image)

    # imageio.mimsave('./comparison_4path_8path_kitti.gif', # output gif
    #                 frames,          # array of input frames
    #                 fps = 10)         # op
    
    # with tempfile.NamedTemporaryFile(suffix='.mp4') as ntp:
    #     imageio.mimwrite(ntp.name, frames, format='mp4', fps=30)