#define uint8_t uchar
#define uint32_t uint

/*
SAD - Sum of Absolute Differences

Function to Perform Sum of absolute differences for two input images for certain disparity range [min_disp,max_disp] and window_size = 2*ksize+1.

Input: 
- left : left image of size height*width 
- right: right image of size height*width
- width : width of image
- height: height of image
- ksize: corresponds to window size to perform SAD --> WSIZE = 2*ksize+1
- min_disp: minimum evaluated disparity
- max_disp: maximum evaluated disparity

Output: 
- cost cube of size (HxWxD) where D is the number of evaluated disparities

Restriciton: The cost cube buffer output is uint8 --> therefore the costs should not exceed 255. 
We use this cost function on hue channel of left and right image. The value range of the hue channel is [0,360]. The costs can therefore be [0,360] but we define max difference 180. If the 
cost exceeds 180, we use 360-cost as cost. (Could be intuitively explained, by the closest way along the circle to go from one color to another)

*/

 // either 64,128 or 256
#define BLOCK_SIZE 256
#define MAX_COST 180


kernel void sad_hue(
    global uint32_t* left_cost_cube, 
    global uint32_t* right_cost_cube,  
    global const uint32_t* left, 
    global const uint32_t* right,
    int width, 
    int height,
    int ksize, 
    int min_disp, 
    int nr_of_disp){


    uint32_t divisor = (2*ksize+1)*(2*ksize+1)*MAX_COST;

    const int x = (get_global_id(0)/nr_of_disp)%width;
    const int y = (get_global_id(0)/nr_of_disp)/width;
    const int d = (get_global_id(0)%nr_of_disp);

    
    uint32_t diff = 0; // temporary variable to store difference in hue
    uint32_t sad_left = 0; // sum value for left cost
    uint32_t sad_right = 0; // sum value for right cost
    uint32_t left_value = 0; // left read value
    uint32_t right_value = 0; // right read value
    bool left_edge_point = false; // to check if window is within image --> if window is out of iamge--> discard pixel and set pixel cost to max
    bool right_edge_point = false;

    for (int i = -ksize;i<ksize+1;i++){
        for (int j = -ksize;j<ksize+1;j++){

            // calculate left cost cube
            if (!left_edge_point && x+i-(d+min_disp)>=0 && x+i<width && y+j>=0 && y+j<height){ // check region
                left_value = left[x+i+(y+j)*width];
                right_value = right[x+i-(d+min_disp)+(y+j)*width];

                diff = abs_diff(right_value,left_value);
                if (diff >180){
                    diff = 360-diff;
                }

                sad_left+=diff;
            }else{
                
                sad_left = divisor;
                left_edge_point = true;
            }
           
            // calculate rightt cost cube
            if (!right_edge_point && x+i>=0 && x+i+(d+min_disp)<width && y+j>=0 && y+j<height){
                left_value = left[x+i+(d+min_disp)+(y+j)*width];
                right_value = right[x+i+(y+j)*width];

                diff = abs_diff(right_value,left_value);
                if (diff >180){
                    diff = 360-diff;
                }
                sad_right+=diff;
            }else{
                sad_right = divisor;
                right_edge_point = true;

            }
        }
    }

    // normalize the value and write it to output buffer

    left_cost_cube[x*nr_of_disp+y*width*nr_of_disp+d] = ((sad_left*MAX_COST)/divisor)>>1;
    right_cost_cube[x*nr_of_disp+y*width*nr_of_disp+d] =((sad_right*MAX_COST)/divisor)>>1;


}