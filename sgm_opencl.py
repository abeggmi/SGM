import pyopencl as cl
import numpy as np
import time
import re
from path_aggregation_new import PathAggregationNew
#import matplotlib.pyplot as plt
from sgm_combine import CombineDisparity
import cv2
import yaml
from scipy.signal import medfilt2d
import toml
import pathlib
import matplotlib.pyplot as plt
# from HighConfPoints.get_high_conf_points_opencl import HighConfidencePoints
# from SpecularHighlightDetection.spec_hightlight_reduction import SpecularDetection
import scipy.io
from matplotlib import cm


class SGM():

    def __init__(self, config_file, width, height, disp_type=None):

        config = toml.load(config_file)
        # read useful configs
        self.ksize_hue = config['cost_pipeline1']['transform']['hsv']['medfilter_size']
        self.min_disp = config['general']['min_disp']
        self.nr_of_disparities = config['general']['nr_of_disparities']
        self.width = width-width%4
        self.height = height-height%4
        self.P1 = config['SGM_parameters']['P1']
        self.P2 = config['SGM_parameters']['P2']
        self.subpixel_disparity = config['SGM_parameters']['subpixel_disparity']
        self.ksize_post_proc = config['post_processing']['median_filter_size']
        self.ksize_SAD = config['cost_pipeline1']['cost_function']['SAD_hue']['ksize_SAD']
        self.cons_type = config['post_processing']['cons_check']['consistency_check_type']
        self.depth_margin = config['post_processing']['cons_check']['depth_margin']
        self.disp_margin = config['post_processing']['cons_check']['disp_margin']
        self.dark_threshold = config['mask']['dark_mask']['dark_threshold']
        self.calibration_file_path = config['general']['calibration_file_path']
        self.focal_length = config['general']['focal_length']
        self.baseline = config['general']['baseline']
        #self.resolution = config['general']['resolution']
        self.wsize_census = config['cost_pipeline2']['cost_function']['extended_census']['Wsize']
        self.ksize_gray = config['cost_pipeline2']['transform']['gray']['medfilter_size']
        self.color_cost_pipeline_active = config['cost_pipeline1']['activate']
        self.grayscale_cost_pipeline_active = config['cost_pipeline2']['activate']
        self.disp_type=disp_type
        self.real_data = config['general']['real_data']
        self.num_paths = config['SGM_parameters']['num_paths']
        self.color_correction = config['cost_pipeline1']['transform']['hsv']['color_correction']
        self.use_high_conf_points = config["high_conf_points"]["use_high_conf_points"]
        self.use_specular_mask = config["specular_mask"]["use_specular_mask"]
        self.use_dark_mask = config["dark_mask"]["use_dark_mask"]
        self.nr_of_iterations = config["SGM_parameters"]["nr_of_iterations"]
        self.score_threshold = config["high_conf_points"]["score_threshold"]
        print("GENERAL SETTINGS: ")
        print("\tmin disp: ", self.min_disp)
        print("\tnr_of_disparities: ", self.nr_of_disparities)
        print("\twidth: ", self.width)
        print("\theight: ", self.height)
        print("\tuse high conf points: ", self.use_high_conf_points)
        print("\tuse specular mask: ", self.use_specular_mask)
        print("\tuse dark mask: ", self.use_dark_mask)
        print("\tscore threshold: ",self.score_threshold)
        
        if (self.color_cost_pipeline_active):
            print("COLOR COST PIPELINE: ")
            print("\tksize_hue: ", self.ksize_hue)
            print("\tksize_SAD: ", self.ksize_SAD)
            print("\tcolor correction: ", self.color_correction)
        if (self.grayscale_cost_pipeline_active):
            print("GRAYSCALE COST PIPELINE: ")
            print("\tksize_gray: ", self.ksize_gray)
            print("\twsize census", self.wsize_census)
        
        print("SGM Settings: ")
        print("\tP1: ", self.P1)
        print("\tP2: ", self.P2)
        print("\tsubpixel disparity: ", self.subpixel_disparity)
        print("\tnum paths: ", self.num_paths)
        print("\tnr of iterations: ", self.nr_of_iterations)

        print("POSTPROCESSING: ")
        print("\tksize_post_proc: ", self.ksize_post_proc)
        if (self.cons_type=="depth"):
            print("\tconsistency type: depth")
            print("\tdepth margin: ", self.depth_margin)
        else:
            print("\tconsistency type: disparity")
            print("\tdisp_margin: ", self.disp_margin)

    
        # instantiate 
        self.combiner = CombineDisparity(config)

        # get calibration parameteres
        if disp_type != 'raw':
            self.c = self.load_camera_params(self.calibration_file_path)

        # prepare openCL 
        platforms = cl.get_platforms() # a platform corresponds to a driver (e.g. AMD)
        platform = platforms[0] # take first platform
        devices = platform.get_devices(cl.device_type.GPU) # get GPU devices of selected platform
        self.device = devices[0] # take first GPU
        self.context = cl.Context([self.device]) # put selected GPU into context object
        self.queue = cl.CommandQueue(self.context, self.device)

        print("Platform:", platform.name)
        print("Device:", self.device.name)


        # set script path
        self.sp = str(pathlib.Path(__file__).parent.resolve())

        # init all functional blocks for Color Matching
        self.init_trafo()
        self.init_medfilt_hue()
        self.init_sad_hue()

        # init all functional blocks for Grayscale Matching
        self.init_rgb2gray()
        self.init_census()
        self.init_medfilt_gray()
        self.init_hamming_distance()

        # init combination of cost buffers
        self.init_combine_buffers()

        #init SGM
        self.init_SGM_opt()
        self.init_add_buffers()
        self.init_disp_sel()

        # init post processing
        self.init_medfilt_disp()


        # init consistency check
        if (self.cons_type=='depth'):
            self.init_cons_check_depth()
            print("focal length: ", self.focal_length)
            print("baseline: ", self.baseline)
        else:
            self.init_cons_check()
        
        # initialize high conf points       
        if (self.use_high_conf_points):
            self.highConfPointsCL = HighConfidencePoints(direction=0)
            self.highConfPointsCR = HighConfidencePoints(direction=1)
        
        # initialize specular highlight detection
        if (self.use_specular_mask):
            self.specDetector = SpecularDetection(self.height, self.width)
        
        self.l = np.asarray([0,6,13,21,31,42,55,71,85,90,90,90,90,90,90,90,90])
        self.r = np.asarray([90,90,90,90,90,90,90,90,85,71,55,42,31,21,13,6])
        

    def match(self, left,right, type=None): 
        start = time.time()
        # nr of iterations for SGM aggregation
        self.nr_of_iterations = 1
        
        # perform specular highlight detection 
        if (self.use_specular_mask):
            specular_mask_left = self.specDetector.run(left)
            specular_mask_right = self.specDetector.run(right)
        
            kernel = np.ones((7,7),np.uint8)
            specular_mask_left = cv2.dilate(np.uint8(specular_mask_left),kernel, iterations=1)
            specular_mask_right = cv2.dilate(np.uint8(specular_mask_left),kernel, iterations=1)
            
            specular_mask_left.astype(bool)
            specular_mask_right.astype(bool)
        
        
        # initialze scores and disp_high_conf DEBUG
        scores_right = None
        disp_high_conf_right = None
        
        # select focal length, if type is None, the focal length from the config.toml is used
        if (type=='CL' and self.real_data):
            self.focal_length = np.float32(self.c.f_01)
            self.baseline = np.float32(self.c.b_01)
        elif(type=='CR' and self.real_data):
            self.focal_length = np.float32(self.c.f_12)
            self.baseline = np.float32(self.c.b_12)
        
        
        if (self.use_high_conf_points):
            # get high confidence points 
            scores_left,disp_high_conf_left= self.highConfPointsCR.get_high_confidence_points(np.float32(left),np.float32(right))
            scores_right,disp_high_conf_right= self.highConfPointsCL.get_high_confidence_points(np.float32(left),np.float32(right))
            
        if (self.color_correction==True):
            left = self.correct_color(left);
            right = self.correct_color(right);
            

        # cut image so width and height do fit
        left_cut = np.ascontiguousarray(left[0:self.height,0:self.width,:],dtype=np.float32)
        right_cut = np.ascontiguousarray(right[0:self.height,0:self.width,:],dtype=np.float32)
        
        # copy left and right image to buffers
        cl.enqueue_copy(self.queue, self.img_in_buffer_left,left_cut)
        cl.enqueue_copy(self.queue, self.img_in_buffer_right,right_cut)

        #run grayscale cost pipeline
        if (self.grayscale_cost_pipeline_active):
            self.grayscale_cost_pipeline()
            

        # run color cost pipeline
        if (self.color_cost_pipeline_active):
            self.color_cost_pipeline()

            #copy value from hsv of left and right image to cpu to apply dark mask 
            left_value = np.zeros((self.height,self.width),dtype=np.uint32)
            right_value = np.zeros((self.height,self.width),dtype=np.uint32)

            cl.enqueue_copy(self.queue, left_value,self.img_value_buffer_left)
            cl.enqueue_copy(self.queue, right_value,self.img_value_buffer_right)
            
            
        # combine buffers
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_combine_buffers_left,global_work_size = (self.gs_combine_buffers,), local_work_size=None).wait()
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_combine_buffers_right,global_work_size = (self.gs_combine_buffers,), local_work_size=None).wait()
        
        
        # Modify Cost Cube (supporting points, specular mask and/or dark mask)
        if (self.use_high_conf_points or self.use_specular_mask or self.use_dark_mask):
            
            # modify cost cubes with supporting points (stuetzstellen)
            left_cost_cube = np.zeros((self.height,self.width,self.nr_of_disparities),dtype=np.uint32)
            right_cost_cube = np.zeros((self.height,self.width, self.nr_of_disparities),dtype=np.uint32)
            
            cl.enqueue_copy(self.queue,left_cost_cube,self.cost_buffer_left) # copy combined cost buffer to cpu
            cl.enqueue_copy(self.queue,right_cost_cube, self.cost_buffer_right)
            ############################################################
            # Use High Conf Points
            ############################################################
            if (self.use_high_conf_points):
                score_threshold = 1
                #modify cost cube at supporting points
                for j in range(self.height):
                    for i in range(self.width):
                        if (scores_left[j,i]>score_threshold):
                            
                            if (self.subpixel_disparity==False):
                                d = np.uint32(disp_high_conf_left[j,i]-self.min_disp)
                                left_cost_cube[j,i,:]=np.ones(self.nr_of_disparities, dtype=np.uint32)*90
                                left_cost_cube[j,i,d]=0
                            elif(self.subpixel_disparity==True):
                                d_round = self.runden(disp_high_conf_left[j,i])
                                rest = disp_high_conf_left[j,i]-d_round

                                d_round=d_round-self.min_disp
                                if (d_round>0 and d_round<(self.nr_of_disparities-1)):
                                    index = rest*16+8
                                    index = np.uint32(index)
                                    left_cost_cube[j,i,:]=np.ones(self.nr_of_disparities,dtype=np.uint32)*90
                                    left_cost_cube[j,i,np.uint32(d_round)]=0
                                    left_cost_cube[j,i,np.uint32(d_round-1)]=self.l[index]
                                    left_cost_cube[j,i,np.uint32(d_round+1)]=self.r[index]
                                elif (d_round==0 or d_round==(self.nr_of_disparities-1)):
                                    left_cost_cube[j,i,:]=np.ones(self.nr_of_disparities,dtype=np.uint32)*90
                                    left_cost_cube[j,i,np.uint32(d_round)]=0     
                                    
                        if (scores_right[j,i]>score_threshold):
                            
                            if (self.subpixel_disparity==False):
                                d = np.uint32(disp_high_conf_right[j,i]-self.min_disp)
                                right_cost_cube[j,i,:]=np.ones(self.nr_of_disparities,dtype=np.uint32)*90
                                right_cost_cube[j,i,d]=0
                            elif(self.subpixel_disparity==True):
                                d_round = self.runden(disp_high_conf_right[j,i])
                                rest = disp_high_conf_right[j,i]-d_round  
                                d_round=d_round-self.min_disp
                                if (d_round>0 and d_round<(self.nr_of_disparities-1)):
                                    index = rest*16+8
                                    index = np.uint32(index)
                                    right_cost_cube[j,i,:]=np.ones(self.nr_of_disparities,dtype=np.uint32)*90
                                    right_cost_cube[j,i,np.uint32(d_round)]=0
                                    right_cost_cube[j,i,np.uint32(d_round-1)]=self.l[index]
                                    right_cost_cube[j,i,np.uint32(d_round+1)]=self.r[index]
                                elif (d_round==0 or d_round==(self.nr_of_disparities-1)):
                                    right_cost_cube[j,i,:]=np.ones(self.nr_of_disparities,dtype=np.uint32)*90
                                    right_cost_cube[j,i,np.uint32(d_round)]=0
            
            ############################################################
            # Use Specular Mask
            ############################################################
            if (self.use_specular_mask):
                for j in range(self.height):
                    for i in range(self.width):
                        if (specular_mask_left[j,i]==True):
                            left_cost_cube[j,i,:]=np.ones(self.nr_of_disparities)*90
                        if (specular_mask_right[j,i]==True):
                            right_cost_cube[j,i,:]=np.ones(self.nr_of_disparities)*90

            
            ############################################################
            # Use dark mask
            ############################################################
            if (self.use_dark_mask and self.color_cost_pipeline_active):
                for j in range(self.height):
                    for i in range(self.width):
                        if (left_value[j,i]<(self.dark_threshold*255)):
                            left_cost_cube[j,i,:]=np.ones(self.nr_of_disparities)*90
                            left_cost_cube[j,i,0]=0
                        if (right_value[j,i]<(self.dark_threshold*255)):
                            right_cost_cube[j,i,:]=np.ones(self.nr_of_disparities)*90
                            right_cost_cube[j,i,0]=0
            cl.enqueue_copy(self.queue,self.cost_buffer_left,left_cost_cube) # copy combined cost buffer to cpu
            cl.enqueue_copy(self.queue, self.cost_buffer_right,right_cost_cube)        
            
        # for i in range(self.nr_of_iterations):
        #perform sgm optimization/aggregation left          
        opt_left = self.m_path_aggregation_new_left.enqueue(self.cost_buffer_left,np.int32(self.width),np.int32(self.height),np.uint32(self.P1),np.uint32(self.P2),np.int32(self.min_disp), self.nr_of_disparities)

        # perform add left

        self.kernel_add_left.set_arg(0,opt_left[0])
        self.kernel_add_left.set_arg(1,opt_left[1])
        self.kernel_add_left.set_arg(2,opt_left[2])
        self.kernel_add_left.set_arg(3,opt_left[3])

        if (self.num_paths==8):
            # print("hello from 8 pfad")
            self.kernel_add_left.set_arg(4,opt_left[4])
            self.kernel_add_left.set_arg(5,opt_left[5])
            self.kernel_add_left.set_arg(6,opt_left[6])
            self.kernel_add_left.set_arg(7,opt_left[7])
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_add_left,global_work_size = (self.gs_add_buffers,), local_work_size=None).wait()
            
            # # copy the aggregated result to cpu
            # left_aggregated_cost_cube = np.zeros((self.height,self.width,self.nr_of_disparities),dtype=np.uint32)
            # cl.enqueue_copy(self.queue,left_aggregated_cost_cube, self.left_aggregated_cost_buffer)
            
            # # divide aggregated result
            # max_val = np.max(left_aggregated_cost_cube)
            # left_aggregated_cost_cube = left_aggregated_cost_cube//(max_val//90)
            
            # # copy to input buffer again
            # cl.enqueue_copy(self.queue,self.cost_buffer_left,left_aggregated_cost_cube) # copy combined cost buffer to cpu
        
        

        # for i in range(self.nr_of_iterations):
        # perform sgm optimization/aggregation right
        opt_right =self.m_path_aggregation_new_right.enqueue(self.cost_buffer_right,np.int32(self.width),np.int32(self.height),np.uint32(self.P1),np.uint32(self.P2),np.int32(self.min_disp), self.nr_of_disparities) 

        #perform add right
        self.kernel_add_right.set_arg(0,opt_right[0])
        self.kernel_add_right.set_arg(1,opt_right[1])
        self.kernel_add_right.set_arg(2,opt_right[2])
        self.kernel_add_right.set_arg(3,opt_right[3])
        
        if (self.num_paths==8):
            self.kernel_add_right.set_arg(4,opt_right[4])
            self.kernel_add_right.set_arg(5,opt_right[5])
            self.kernel_add_right.set_arg(6,opt_right[6])
            self.kernel_add_right.set_arg(7,opt_right[7])
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_add_right,global_work_size = (self.gs_add_buffers,), local_work_size=None).wait()

            # # copy the aggregated result to cpu
            # right_aggregated_cost_cube = np.zeros((self.height,self.width,self.nr_of_disparities),dtype=np.uint32)
            # cl.enqueue_copy(self.queue,right_aggregated_cost_cube, self.right_aggregated_cost_buffer)
            
            # # divide aggregated result
            # max_val = np.max(right_aggregated_cost_cube)
            # right_aggregated_cost_cube = right_aggregated_cost_cube//(max_val//90)
            
            # # copy to input buffer again
            # cl.enqueue_copy(self.queue,self.cost_buffer_right,right_aggregated_cost_cube) # copy combined cost buffer to cpu
        
        # perform disparity selection
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_disp_sel_left,global_work_size = (self.gs_disp_sel,), local_work_size = (self.ls_disp_sel,)).wait()
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_disp_sel_right,global_work_size = (self.gs_disp_sel,), local_work_size = (self.ls_disp_sel,)).wait()

        # perform median filter on disparity
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_medfilt_disp_left,global_work_size = (self.gs_medfilt_disp,), local_work_size = None).wait()
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_medfilt_disp_right,global_work_size = (self.gs_medfilt_disp,), local_work_size = None).wait()

        # copy disparity result left to cpu
        left_disp = np.zeros((self.height,self.width),dtype=np.uint32)
        cl.enqueue_copy(self.queue, left_disp,self.medfilt_out_buffer_left_disp)

        # copy disparity result right to cpu
        right_disp = np.zeros((self.height,self.width),dtype=np.uint32)
        cl.enqueue_copy(self.queue, right_disp,self.medfilt_out_buffer_right_disp)

        # perform consistency check
        if (self.disp_type!="raw"):

            if (self.cons_type=='depth'):
                # transform disparities to depth
                cl.enqueue_nd_range_kernel(self.queue,self.kernel_depth_left,global_work_size = (self.gs_kernel_depth,), local_work_size = None).wait()
                cl.enqueue_nd_range_kernel(self.queue,self.kernel_depth_right,global_work_size = (self.gs_kernel_depth,), local_work_size = None).wait()
                
                #perform consitency check
                cl.enqueue_nd_range_kernel(self.queue,self.kernel_cons,global_work_size = (self.gs_kernel_cons,), local_work_size = None).wait()
            
                left_cons = np.zeros((self.height, self.width),dtype=np.float32)
                right_cons = np.zeros((self.height, self.width),dtype=np.float32)

                cl.enqueue_copy(self.queue, left_cons,self.left_cons_buffer)
                cl.enqueue_copy(self.queue, right_cons,self.right_cons_buffer)

            else:
                cl.enqueue_nd_range_kernel(self.queue,self.kernel_cons_check,global_work_size = (self.gs_const_check,), local_work_size = None).wait()

                left_cons = np.zeros((self.height, self.width),dtype=np.uint16)
                right_cons = np.zeros((self.height, self.width),dtype=np.uint16)

                cl.enqueue_copy(self.queue, left_cons,self.left_cons_buffer)
                cl.enqueue_copy(self.queue, right_cons,self.right_cons_buffer)

  
            if (self.color_cost_pipeline_active):
                # apply dark mask --> values are from 0 to 255
                idx = np.where(left_value<(self.dark_threshold*255))
                left_disp[idx]=0

                idx = np.where(right_value<(self.dark_threshold*255))
                right_disp[idx]=0

            # apply consistency threshold
            if (self.cons_type=='depth'):
                idx = np.where(left_cons>self.depth_margin)
                left_disp[idx]=0

                idx = np.where(right_cons>self.depth_margin)
                right_disp[idx]=0
            else:
                idx = np.where(left_cons>self.disp_margin)
                left_disp[idx]=0

                idx = np.where(right_cons>self.disp_margin)
                right_disp[idx]=0
                
        if (self.use_specular_mask):
            idx = np.where(specular_mask_right==True)
            right_disp[idx]=0

            idx = np.where(specular_mask_left==True)
            left_disp[idx]=0
        # if (self.use_high_conf_points==True): # replace the matched disparity with high conf points, to prevent falsification of high ocnf points
        #     idx = np.where(scores_left>score_threshold)
        #     left_disp[idx]=np.uint32(disp_high_conf_left[idx]*16)
            
        #     idx = np.where(scores_right>score_threshold)
        #     right_disp[idx]=np.uint32(disp_high_conf_right[idx]*16)
        
        left_disp[left_disp<=self.min_disp]=0
        right_disp[right_disp<=self.min_disp]=0
            
        # X = np.arange(0, 400, 1)
        # Y = np.arange(0, 400, 1)   
        # X,Y = np.meshgrid(X,Y)
        # right_disp = np.float32(right_disp)/16
        # right_disp[right_disp==0]=np.nan
        # fig , ax = plt.subplots(subplot_kw={"projection":"3d"})
        # surf = ax.plot_surface(X, Y, np.float32(right_disp), cmap=cm.rainbow,
        #                linewidth=0)
        
        # fig = plt.figure()
        # plt.imshow(np.uint32(right))
        
        # fig = plt.figure()
        # plt.imshow(right_disp)
        # plt.show()
        
        stop = time.time()
        # print((stop-start))
        return left_disp, right_disp
        
    def correct_color(self,img):
        img_res = np.zeros(img.shape)
        img_res[:,:,0]=1.1215*img[:,:,0]-0.3410*img[:,:,1]-0.0381*img[:,:,2]
        img_res[:,:,1]=-0.3288*img[:,:,0]+1.4091*img[:,:,1]-0.6474*img[:,:,2]
        img_res[:,:,2]=-0.1384*img[:,:,0]-0.5954*img[:,:,1]+1.3218*img[:,:,2]

        return img_res


    def color_cost_pipeline(self):
        
        # rgb2 hsv conversion left and right
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_hsv_trafo_left,global_work_size = (self.gs_hsv_trafo,), local_work_size=None).wait()
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_hsv_trafo_right,global_work_size = (self.gs_hsv_trafo,), local_work_size=None).wait()
    
         # # median filter
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_medfilt_hue_left,global_work_size = (self.gs_medfilt_hue,), local_work_size = None).wait()
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_medfilt_hue_right,global_work_size = (self.gs_medfilt_hue,), local_work_size = None).wait()

        # run sad cost function
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_sad_hue,global_work_size = (self.gs_sad_hue,), local_work_size = (self.ls_sad_hue,)).wait()

    def grayscale_cost_pipeline(self):
        # # rgb2gray conversion

        cl.enqueue_nd_range_kernel(self.queue,self.kernel_rgb2gray_left,global_work_size = (self.gs_rgb2gray,), local_work_size=None).wait()
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_rgb2gray_right,global_work_size = (self.gs_rgb2gray,), local_work_size=None).wait()

        # medianfilter grayscale image
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_medfilt_gray_left,global_work_size = (self.gs_medfilt_gray,), local_work_size = None).wait()
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_medfilt_gray_right,global_work_size = (self.gs_medfilt_gray,), local_work_size = None).wait()

        # census transform
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_census_left,global_work_size = self.global_size_census, local_work_size=self.local_size_census).wait()
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_census_right,global_work_size = self.global_size_census, local_work_size=self.local_size_census).wait()

        # hamming distance
        cl.enqueue_nd_range_kernel(self.queue,self.kernel_hamming,global_work_size = (self.gs_hamming,), local_work_size = (self.ls_hamming,)).wait()
       
    
    def init_trafo(self):

        # hsv trafo kernel
        numValue = np.int32(self.width*self.height);
        numBytesIn = self.width*self.height*3*4;
        numBytesOut = self.width*self.height*4;

        self.img_in_buffer_left= cl.Buffer(self.context, flags=cl.mem_flags.READ_ONLY, size=numBytesIn)
        self.img_hue_buffer_left = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytesOut)
        self.img_sat_buffer_left = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytesOut)
        self.img_value_buffer_left = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytesOut)

        self.img_in_buffer_right= cl.Buffer(self.context, flags=cl.mem_flags.READ_ONLY, size=numBytesIn)
        self.img_hue_buffer_right = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytesOut)
        self.img_sat_buffer_right = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytesOut)
        self.img_value_buffer_right = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytesOut)

        # compile the program
        program = cl.Program(self.context, open(self.sp+'/ocl/hsv_trafo.cl').read()).build()
        self.kernel_hsv_trafo_left = cl.Kernel(program, 'rgb2hsv')
        self.kernel_hsv_trafo_right = cl.Kernel(program, 'rgb2hsv')

        self.kernel_hsv_trafo_left.set_arg(0,self.img_in_buffer_left)
        self.kernel_hsv_trafo_left.set_arg(1,self.img_hue_buffer_left)
        self.kernel_hsv_trafo_left.set_arg(2,self.img_sat_buffer_left)
        self.kernel_hsv_trafo_left.set_arg(3,self.img_value_buffer_left)
        self.kernel_hsv_trafo_left.set_arg(4,numValue)

        
        self.kernel_hsv_trafo_right.set_arg(0,self.img_in_buffer_right)
        self.kernel_hsv_trafo_right.set_arg(1,self.img_hue_buffer_right)
        self.kernel_hsv_trafo_right.set_arg(2,self.img_sat_buffer_right)
        self.kernel_hsv_trafo_right.set_arg(3,self.img_value_buffer_right)
        self.kernel_hsv_trafo_right.set_arg(4,numValue)

        self.gs_hsv_trafo = self.width*self.height

    def init_medfilt_hue(self):

        numBytes = self.width*self.height*4 
        self.medfilt_out_buffer_left = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.medfilt_out_buffer_right = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)

        # compile the program
        kernel_src = open(self.sp+'/ocl/medfilt2d.cl').read()
        kernel_KSIZE = '#define KSIZE ' +str(self.ksize_hue) + '\n'
        kernel_src = re.sub("@KSIZE@",kernel_KSIZE,kernel_src)
        program = cl.Program(self.context, kernel_src).build()

        self.kernel_medfilt_hue_left = cl.Kernel(program, 'medfilt2d')
        self.kernel_medfilt_hue_right = cl.Kernel(program, 'medfilt2d')

        # set kernel arguments
        self.kernel_medfilt_hue_left.set_arg(0,self.img_hue_buffer_left)
        self.kernel_medfilt_hue_left.set_arg(1,self.medfilt_out_buffer_left)
        self.kernel_medfilt_hue_left.set_arg(2,np.int32(self.width))
        self.kernel_medfilt_hue_left.set_arg(3,np.int32(self.height))
        self.kernel_medfilt_hue_left.set_arg(4,np.int32(self.ksize_hue))

        
        # set kernel arguments
        self.kernel_medfilt_hue_right.set_arg(0,self.img_hue_buffer_right)
        self.kernel_medfilt_hue_right.set_arg(1,self.medfilt_out_buffer_right)
        self.kernel_medfilt_hue_right.set_arg(2,np.int32(self.width))
        self.kernel_medfilt_hue_right.set_arg(3,np.int32(self.height))
        self.kernel_medfilt_hue_right.set_arg(4,np.int32(self.ksize_hue))

        self.gs_medfilt_hue = self.width*self.height

    def init_sad_hue(self):

        numBytes = self.width*self.height*self.nr_of_disparities*4
        self.left_cost_buffer = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.right_cost_buffer = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)

        # compile the program
        program = cl.Program(self.context, open(self.sp+'/ocl/sad_hue.cl').read()).build()
        self.kernel_sad_hue = cl.Kernel(program, 'sad_hue')

        self.kernel_sad_hue.set_arg(0,self.left_cost_buffer)
        self.kernel_sad_hue.set_arg(1,self.right_cost_buffer)
        self.kernel_sad_hue.set_arg(2,self.medfilt_out_buffer_left)
        self.kernel_sad_hue.set_arg(3,self.medfilt_out_buffer_right)
        self.kernel_sad_hue.set_arg(4,np.int32(self.width))
        self.kernel_sad_hue.set_arg(5,np.int32(self.height))
        self.kernel_sad_hue.set_arg(6, np.int32(self.ksize_SAD))
        self.kernel_sad_hue.set_arg(7,np.int32(self.min_disp))
        self.kernel_sad_hue.set_arg(8,np.int32(self.nr_of_disparities))


        self.gs_sad_hue =self.width*self.height*self.nr_of_disparities
        self.ls_sad_hue = 256

    def init_rgb2gray(self):

        # no buffer is allocated, since we can use the ones from hsv trafo
        numValue = np.int32(self.width*self.height)
        numBytes = self.width*self.height # uint8 output
        self.gray_buffer_left = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.gray_buffer_right = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)

        program = cl.Program(self.context, open(self.sp+'/ocl/rgb2gray.cl').read()).build()
        self.kernel_rgb2gray_left = cl.Kernel(program, 'rgb2gray')
        self.kernel_rgb2gray_right = cl.Kernel(program, 'rgb2gray')

        self.kernel_rgb2gray_left.set_arg(0,self.img_in_buffer_left)
        self.kernel_rgb2gray_left.set_arg(1,self.gray_buffer_left)
        self.kernel_rgb2gray_left.set_arg(2,numValue)

        self.kernel_rgb2gray_right.set_arg(0,self.img_in_buffer_right)
        self.kernel_rgb2gray_right.set_arg(1,self.gray_buffer_right)
        self.kernel_rgb2gray_right.set_arg(2,numValue)


        self.gs_rgb2gray = self.width*self.height
        ls = None

    def init_medfilt_gray(self):

        numBytes = self.width*self.height*4 
        self.medfilt_out_buffer_left_gray = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.medfilt_out_buffer_right_gray = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)

        # compile the program
        kernel_src = open(self.sp+'/ocl/medfilt2d_gray.cl').read()
        kernel_KSIZE = '#define KSIZE ' +str(self.ksize_gray) + '\n'
        kernel_src = re.sub("@KSIZE@",kernel_KSIZE,kernel_src)
        program = cl.Program(self.context, kernel_src).build()

        self.kernel_medfilt_gray_left = cl.Kernel(program, 'medfilt2d')
        self.kernel_medfilt_gray_right = cl.Kernel(program, 'medfilt2d')

        # set kernel arguments
        self.kernel_medfilt_gray_left.set_arg(0,self.gray_buffer_left)
        self.kernel_medfilt_gray_left.set_arg(1,self.medfilt_out_buffer_left_gray)
        self.kernel_medfilt_gray_left.set_arg(2,np.int32(self.width))
        self.kernel_medfilt_gray_left.set_arg(3,np.int32(self.height))
        self.kernel_medfilt_gray_left.set_arg(4,np.int32(self.ksize_gray))

        
        # set kernel arguments
        self.kernel_medfilt_gray_right.set_arg(0,self.gray_buffer_right)
        self.kernel_medfilt_gray_right.set_arg(1,self.medfilt_out_buffer_right_gray)
        self.kernel_medfilt_gray_right.set_arg(2,np.int32(self.width))
        self.kernel_medfilt_gray_right.set_arg(3,np.int32(self.height))
        self.kernel_medfilt_gray_right.set_arg(4,np.int32(self.ksize_gray))

        self.gs_medfilt_gray = self.width*self.height

    def init_census(self):
        # Parameters
        BLOCK_SIZE = np.int32(128)
        self.WINDOW_WIDTH = np.int32(self.wsize_census)
        self.WINDOW_HEIGHT = np.int32(self.wsize_census)
        LINES_PER_BLOCK = np.int32(16);
    
        # allocate buffers
        numBytes = self.width*self.height*4
        self.census_output_left = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.census_output_right = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)

        # compile kernel
        kernel_src = open(self.sp+'/ocl/census.cl').read()
        kernel_WINDOW_HEIGHT = "#define WINDOW_HEIGHT " + str(self.WINDOW_HEIGHT)+"\n"
        kernel_WINDOW_WIDTH = "#define WINDOW_WIDTH "+str(self.WINDOW_WIDTH)+"\n"
        kernel_src = re.sub("@WINDOW_WIDTH@",kernel_WINDOW_WIDTH,kernel_src)
        kernel_src = re.sub("@WINDOW_HEIGHT@",kernel_WINDOW_HEIGHT,kernel_src)
        program = cl.Program(self.context,kernel_src).build()

        self.kernel_census_left = cl.Kernel(program, 'census_transform_kernel')
        self.kernel_census_right = cl.Kernel(program, 'census_transform_kernel')


        self.kernel_census_left.set_arg(0,self.census_output_left)
        self.kernel_census_left.set_arg(1,self.gray_buffer_left)
        self.kernel_census_left.set_arg(2,np.int32(self.width))
        self.kernel_census_left.set_arg(3,np.int32(self.height))
        self.kernel_census_left.set_arg(4,np.int32(self.width))

        self.kernel_census_right.set_arg(0,self.census_output_right)
        self.kernel_census_right.set_arg(1,self.gray_buffer_right)
        self.kernel_census_right.set_arg(2,np.int32(self.width))
        self.kernel_census_right.set_arg(3,np.int32(self.height))
        self.kernel_census_right.set_arg(4,np.int32(self.width))


        width_per_block = np.int32(BLOCK_SIZE-self.WINDOW_WIDTH+1)
        height_per_block = np.int32(LINES_PER_BLOCK);

        self.global_size_census = ((self.width+width_per_block-1)//width_per_block*BLOCK_SIZE,(self.height+height_per_block-1)//height_per_block)
        self.local_size_census = (BLOCK_SIZE,1)

    def init_hamming_distance(self):

        numBytes = self.width*self.height*self.nr_of_disparities*4 # uint32
        max_cost = np.uint32(self.wsize_census**2/2)

        self.left_cost_buffer_hamming = cl.Buffer(self.context, flags=cl.mem_flags.WRITE_ONLY, size=numBytes)
        self.right_cost_buffer_hamming = cl.Buffer(self.context, flags=cl.mem_flags.WRITE_ONLY, size=numBytes)

        # compile the program
        self.program = cl.Program(self.context, open(self.sp+'/ocl/hamming_distance.cl').read()).build()
        self.kernel_hamming = cl.Kernel(self.program, 'hamming_distance')


        self.kernel_hamming.set_arg(0,self.left_cost_buffer_hamming)
        self.kernel_hamming.set_arg(1,self.right_cost_buffer_hamming)
        self.kernel_hamming.set_arg(2,self.census_output_left)
        self.kernel_hamming.set_arg(3,self.census_output_right)
        self.kernel_hamming.set_arg(4,np.int32(self.width))
        self.kernel_hamming.set_arg(5,np.int32(self.height))
        self.kernel_hamming.set_arg(6,np.int32(self.min_disp))
        self.kernel_hamming.set_arg(7,np.int32(self.nr_of_disparities))
        self.kernel_hamming.set_arg(8,np.uint32(max_cost))

        self.gs_hamming =self.width*self.height*self.nr_of_disparities
        self.ls_hamming = 256

    def init_combine_buffers(self):

        numBytes = self.width*self.height*self.nr_of_disparities*4 # uint32
        self.cost_buffer_left = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.cost_buffer_right = cl.Buffer(self.context, flags=cl.mem_flags.WRITE_ONLY, size=numBytes)

        program = cl.Program(self.context, open(self.sp+'/ocl/combine_buffers.cl').read()).build()
        self.kernel_combine_buffers_left = cl.Kernel(program, 'combine_buffers')
        self.kernel_combine_buffers_right = cl.Kernel(program, 'combine_buffers')

        self.kernel_combine_buffers_left.set_arg(0,self.left_cost_buffer)
        self.kernel_combine_buffers_left.set_arg(1,self.left_cost_buffer_hamming)
        self.kernel_combine_buffers_left.set_arg(2,self.cost_buffer_left)
        if (self.grayscale_cost_pipeline_active and self.color_cost_pipeline_active): # range of color 0-90, range of hamming 0-24 if both are used, divide color by two and multiply gray by 2
            self.kernel_combine_buffers_left.set_arg(3,np.int32(-1))
            self.kernel_combine_buffers_left.set_arg(4,np.int32(1))
        elif(self.color_cost_pipeline_active): # if color only --> keep costs in range 0-90
            self.kernel_combine_buffers_left.set_arg(3,np.int32(0))
            self.kernel_combine_buffers_left.set_arg(4,np.int32(0))
        elif(self.grayscale_cost_pipeline_active):
            self.kernel_combine_buffers_left.set_arg(3,np.int32(0))
            self.kernel_combine_buffers_left.set_arg(4,np.int32(2))
        

        
        self.kernel_combine_buffers_right.set_arg(0,self.right_cost_buffer)
        self.kernel_combine_buffers_right.set_arg(1,self.right_cost_buffer_hamming)
        self.kernel_combine_buffers_right.set_arg(2,self.cost_buffer_right)
        if (self.grayscale_cost_pipeline_active and self.color_cost_pipeline_active): # range of color 0-90, range of hamming 0-24 if both are used, divide color by two and multiply gray by 2
            self.kernel_combine_buffers_right.set_arg(3,np.int32(-1))
            self.kernel_combine_buffers_right.set_arg(4,np.int32(1))
        elif(self.color_cost_pipeline_active):
            self.kernel_combine_buffers_right.set_arg(3,np.int32(0))
            self.kernel_combine_buffers_right.set_arg(4,np.int32(0))
        elif(self.grayscale_cost_pipeline_active):
            self.kernel_combine_buffers_right.set_arg(3,np.int32(0))
            self.kernel_combine_buffers_right.set_arg(4,np.int32(2))
        
        self.gs_combine_buffers = self.width*self.height*self.nr_of_disparities


    def init_SGM_opt(self):

        self.m_path_aggregation_new_left = PathAggregationNew(max_disparity=self.nr_of_disparities,context=self.context, device= self.device, queue=self.queue, height = self.height, width = self.width, NUM_PATHS=self.num_paths)
        self.m_path_aggregation_new_right = PathAggregationNew(max_disparity=self.nr_of_disparities,context=self.context, device= self.device, queue=self.queue, height = self.height, width = self.width, NUM_PATHS=self.num_paths)


    def init_add_buffers(self):
        
        numBytes = self.width*self.height*self.nr_of_disparities*4
        self.left_aggregated_cost_buffer = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.right_aggregated_cost_buffer = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)

        # compile the program
        if (self.num_paths==4):
            program = cl.Program(self.context, open(self.sp+'/ocl/add_buffers.cl').read()).build()
            self.kernel_add_left = cl.Kernel(program, 'add_buffers')
            self.kernel_add_right = cl.Kernel(program, 'add_buffers')

            self.kernel_add_left.set_arg(4,self.left_aggregated_cost_buffer)
            self.kernel_add_right.set_arg(4,self.right_aggregated_cost_buffer)
        elif(self.num_paths==8):
            program = cl.Program(self.context, open(self.sp+'/ocl/add_buffers.cl').read()).build()
            self.kernel_add_left = cl.Kernel(program, 'add_buffers_8path')
            self.kernel_add_right = cl.Kernel(program, 'add_buffers_8path')

            self.kernel_add_left.set_arg(8,self.left_aggregated_cost_buffer)
            self.kernel_add_right.set_arg(8,self.right_aggregated_cost_buffer)

        self.gs_add_buffers = self.width*self.height*self.nr_of_disparities

    def init_disp_sel(self):

        numBytes = self.width*self.height*4
        self.disp_buffer_left = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE,size=numBytes)
        self.disp_buffer_right = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE,size=numBytes)
        # compile the program

        kernel_src = open(self.sp+'/ocl/disp_sel.cl').read()

        kernel_MAX_DISPARITY = "#define MAX_DISPARITY "+ str(self.nr_of_disparities)+"\n"
        if (self.subpixel_disparity):
            kernel_SUBPIXEL_ENABLE = "#define SUBPIXEL_ENABLE "+ str(1)+ "\n"
        else:
            kernel_SUBPIXEL_ENABLE = "#define SUBPIXEL_ENABLE "+ str(0)+ "\n"

        kernel_src = re.sub("@MAX_DISPARITY@",kernel_MAX_DISPARITY,kernel_src)
        kernel_src = re.sub("@SUBPIXEL_ENABLE@",kernel_SUBPIXEL_ENABLE,kernel_src)

        program = cl.Program(self.context, kernel_src).build()
        self.kernel_disp_sel_left = cl.Kernel(program, 'disp_sel')
        self.kernel_disp_sel_right = cl.Kernel(program, 'disp_sel')

        
        self.kernel_disp_sel_left.set_arg(0,self.left_aggregated_cost_buffer)
        self.kernel_disp_sel_left.set_arg(1,self.disp_buffer_left)
        self.kernel_disp_sel_left.set_arg(2,np.int32(self.width))
        self.kernel_disp_sel_left.set_arg(3,np.int32(self.height))
        self.kernel_disp_sel_left.set_arg(4,np.int32(self.nr_of_disparities))
        self.kernel_disp_sel_left.set_arg(5,np.int32(self.min_disp))

        
        self.kernel_disp_sel_right.set_arg(0,self.right_aggregated_cost_buffer)
        self.kernel_disp_sel_right.set_arg(1,self.disp_buffer_right)
        self.kernel_disp_sel_right.set_arg(2,np.int32(self.width))
        self.kernel_disp_sel_right.set_arg(3,np.int32(self.height))
        self.kernel_disp_sel_right.set_arg(4,np.int32(self.nr_of_disparities))
        self.kernel_disp_sel_right.set_arg(5,np.int32(self.min_disp))

        self.gs_disp_sel = self.width*self.height*32
        self.ls_disp_sel = 32

    def init_medfilt_disp(self):

        numBytes = self.width*self.height*4 
        # self.medfilt_in_buffer_disp= cl.Buffer(self.context, flags=cl.mem_flags.READ_ONLY, size=numBytes)
        self.medfilt_out_buffer_left_disp = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.medfilt_out_buffer_right_disp = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)

        # compile the program
        kernel_src = open(self.sp+'/ocl/medfilt2d.cl').read()
        kernel_KSIZE = '#define KSIZE ' +str(self.ksize_post_proc) + '\n'
        kernel_src = re.sub("@KSIZE@",kernel_KSIZE,kernel_src)
        program = cl.Program(self.context, kernel_src).build()

        self.kernel_medfilt_disp_left = cl.Kernel(program, 'medfilt2d')
        self.kernel_medfilt_disp_right = cl.Kernel(program, 'medfilt2d')

        # set kernel arguments
        self.kernel_medfilt_disp_left.set_arg(0,self.disp_buffer_left)
        self.kernel_medfilt_disp_left.set_arg(1,self.medfilt_out_buffer_left_disp)
        self.kernel_medfilt_disp_left.set_arg(2,np.int32(self.width))
        self.kernel_medfilt_disp_left.set_arg(3,np.int32(self.height))
        self.kernel_medfilt_disp_left.set_arg(4,np.int32(self.ksize_hue))

        self.kernel_medfilt_disp_right.set_arg(0,self.disp_buffer_right)
        self.kernel_medfilt_disp_right.set_arg(1,self.medfilt_out_buffer_right_disp)
        self.kernel_medfilt_disp_right.set_arg(2,np.int32(self.width))
        self.kernel_medfilt_disp_right.set_arg(3,np.int32(self.height))
        self.kernel_medfilt_disp_right.set_arg(4,np.int32(self.ksize_hue))

        self.gs_medfilt_disp = self.width*self.height

    def init_cons_check(self):

        numBytes = self.width*self.height*2
        self.left_cons_buffer = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)
        self.right_cons_buffer = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytes)

        # compile the program
        program = cl.Program(self.context, open(self.sp+'/ocl/consistency_check.cl').read()).build()
        self.kernel_cons_check = cl.Kernel(program, 'consistency_check')

        self.kernel_cons_check.set_arg(0,self.medfilt_out_buffer_left_disp)
        self.kernel_cons_check.set_arg(1,self.medfilt_out_buffer_right_disp)
        self.kernel_cons_check.set_arg(2,self.left_cons_buffer)
        self.kernel_cons_check.set_arg(3,self.right_cons_buffer)
        self.kernel_cons_check.set_arg(4,np.int32(self.width))
        self.kernel_cons_check.set_arg(5,np.int32(self.height))
        
        self.gs_const_check = self.width*self.height

    def init_cons_check_depth(self):

        numBytesDepth = self.width*self.height*4
        self.left_depth_buffer = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytesDepth)
        self.right_depth_buffer = cl.Buffer(self.context, flags=cl.mem_flags.READ_WRITE, size=numBytesDepth)

        numBytesCons = self.width*self.height*4
        self.left_cons_buffer = cl.Buffer(self.context, flags=cl.mem_flags.WRITE_ONLY, size=numBytesCons)
        self.right_cons_buffer = cl.Buffer(self.context, flags=cl.mem_flags.WRITE_ONLY, size=numBytesCons)

        
        # compile the program for calculation of disp to depth
        program = cl.Program(self.context, open(self.sp+'/ocl/calc_depth_from_disp.cl').read()).build() 
        self.kernel_depth_left = cl.Kernel(program, 'calc_depth_from_disp')  
        self.kernel_depth_right = cl.Kernel(program, 'calc_depth_from_disp')  

        self.kernel_depth_left.set_arg(0,self.medfilt_out_buffer_left_disp)
        self.kernel_depth_left.set_arg(1,self.left_depth_buffer)
        self.kernel_depth_left.set_arg(2,np.float32(self.focal_length))
        self.kernel_depth_left.set_arg(3,np.float32(self.baseline))

        self.kernel_depth_right.set_arg(0,self.medfilt_out_buffer_right_disp)
        self.kernel_depth_right.set_arg(1,self.right_depth_buffer)
        self.kernel_depth_right.set_arg(2,np.float32(self.focal_length))
        self.kernel_depth_right.set_arg(3,np.float32(self.baseline))

        self.gs_kernel_depth = self.width*self.height

         # compile the program
        program = cl.Program(self.context, open(self.sp+'/ocl/consistency_check_depth.cl').read()).build()
        self.kernel_cons = cl.Kernel(program, 'consistency_check_depth')

        self.kernel_cons.set_arg(0,self.medfilt_out_buffer_left_disp)
        self.kernel_cons.set_arg(1,self.medfilt_out_buffer_right_disp)
        self.kernel_cons.set_arg(2,self.left_depth_buffer)
        self.kernel_cons.set_arg(3,self.right_depth_buffer)
        self.kernel_cons.set_arg(4,self.left_cons_buffer)
        self.kernel_cons.set_arg(5,self.right_cons_buffer)
        self.kernel_cons.set_arg(6,np.int32(self.width))
        self.kernel_cons.set_arg(7,np.int32(self.height))

        self.gs_kernel_cons = self.width*self.height
    
    def release_buffers(self):

        self.img_in_buffer_left.release()
        self.img_hue_buffer_left.release()
        self.img_sat_buffer_left.release()
        self.img_value_buffer_left.release()

        self.img_in_buffer_right.release()
        self.img_hue_buffer_right.release()
        self.img_sat_buffer_right.release()
        self.img_value_buffer_right.release()

        self.medfilt_out_buffer_left.release()
        self.medfilt_out_buffer_right.release()

        self.left_cost_buffer.release()
        self.right_cost_buffer.release()

        self.gray_buffer_left.release()
        self.gray_buffer_right.release()

        self.census_output_left.release()
        self.census_output_right.release()

        self.medfilt_out_buffer_left_gray.release()
        self.medfilt_out_buffer_right_gray.release()

        self.left_cost_buffer_hamming.release()
        self.right_cost_buffer_hamming.release()

        self.cost_buffer_left.release()
        self.cost_buffer_right.release()

        self.m_path_aggregation_new_left.release_buffers()
        self.m_path_aggregation_new_right.release_buffers()

        self.left_aggregated_cost_buffer.release()
        self.right_aggregated_cost_buffer.release()

        self.disp_buffer_left.release()
        self.disp_buffer_right.release()

        self.medfilt_out_buffer_left_disp.release()
        self.medfilt_out_buffer_right_disp.release()

        if (self.cons_type=='depth'):
            self.left_depth_buffer.release()
            self.right_depth_buffer.release()

            self.left_cons_buffer.release()
            self.right_cons_buffer.release()
        else:
            self.left_cons_buffer.release()
            self.right_cons_buffer.release()
        print("release done")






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
    
    def runden(self,number):
        number_int = np.int32(number)
        number_nachkomma = number-np.float32(number_int)

        if (number_nachkomma>0.4375):
            number_int = number_int+1
    
        return number_int



















