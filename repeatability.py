import toml
import os
import cv2
from sgm_opencl import SGM
import numpy as np
import time
import matplotlib.pyplot as plt

def repeatability():

    config = toml.load("config_rep.toml")

    nr_of_images_per_scene = 4
    img_list = sorted(os.listdir(config['general']['folder_path']))
    output_folder = config['general']['output_folder_path']
    nr_of_evaluations = len(img_list)//3*2

    left_path =  os.path.join(config['general']['folder_path'],img_list[0])
    left = cv2.imread(left_path)

    width = left.shape[1]
    height = left.shape[0]

    if (not os.path.exists(output_folder)):
        # create folder
        os.mkdir(output_folder)



    sgm = SGM(config,width,height)  

    for i in range(1):
        print("nr: ", i , " of ", nr_of_evaluations)
        left_path = os.path.join(config['general']['folder_path'],img_list[nr_of_images_per_scene*i])
        middle_left_path = os.path.join(config['general']['folder_path'],img_list[nr_of_images_per_scene*i+1])
        middle_right_path = os.path.join(config['general']['folder_path'],img_list[nr_of_images_per_scene*i+2])
        right_path = os.path.join(config['general']['folder_path'],img_list[nr_of_images_per_scene*i+3])

        left = cv2.imread(left_path)
        middle_left = cv2.imread(middle_left_path)
        middle_right = cv2.imread(middle_right_path)
        right = cv2.imread(right_path)

        left = cv2.cvtColor(left,cv2.COLOR_BGR2RGB)
        middle_left = cv2.cvtColor(middle_left,cv2.COLOR_BGR2RGB)
        middle_right = cv2.cvtColor(middle_right,cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(right,cv2.COLOR_BGR2RGB)

        left = np.float32(left)
        middle_left = np.float32(middle_left)
        middle_right = np.float32(middle_right)
        right = np.float32(right)

        start = time.time()
        left_disp, middle_left_disp=sgm.match(left, middle_left, "CL")
        middle_right_disp, right_disp = sgm.match(middle_left, right, "CR")
        stop = time.time()

        # middle_left_disp[:,250:400] = np.zeros(middle_left_disp[:,250:400].shape)
        # middle_right_disp[:,0:150]=np.zeros(middle_right_disp[:,0:150].shape)

        runtime_string = "sgm execution time: " + str(np.round((stop-start)*1000)) + "[msec] " + str(np.round(1/(stop-start))) + "[FPS]"
        # plt.imshow(middle_left_disp/16)
        # plt.title(runtime_string)
        # plt.clim([50,178])
        # plt.colorbar()
        # plt.draw()
        # plt.pause(0.0001)
        # plt.clf()
        plt.figure()
        plt.imshow(middle_left_disp/16)
        plt.clim([50,178])
        plt.show()


        #save images
        filename = os.path.basename(left_path)
        cv2.imwrite(os.path.join(output_folder,filename),np.uint16(middle_left_disp))
        filename = os.path.basename(middle_left_path)
        cv2.imwrite(os.path.join(output_folder,filename),np.uint16(middle_right_disp))
        filename = os.path.basename(middle_right_path)
        cv2.imwrite(os.path.join(output_folder,filename),np.uint16(middle_left_disp))




if __name__ == '__main__':
    repeatability()