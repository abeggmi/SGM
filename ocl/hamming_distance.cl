#define uint8_t uchar
#define uint32_t uint

kernel void hamming_distance(
    global uint32_t* left_cost_cube,
    global uint32_t* right_cost_cube,
    global const uint32_t* left, 
    global const uint32_t* right,
    int width, 
    int height,
    int min_disp,
    int nr_of_disp,
    uint32_t max_cost
){

    const int x = (get_global_id(0)/nr_of_disp)%width;
    const int y = (get_global_id(0)/nr_of_disp)/width;
    const int d = (get_global_id(0)%nr_of_disp);
    uint32_t left_value = 0;
    uint32_t right_value = 0;



        // left cost cube
    if (x-(d+min_disp)>=0){
        left_value = left[x+y*width];
        right_value = right[x-(d+min_disp)+y*width];
        left_cost_cube[x*nr_of_disp+y*nr_of_disp*width+d] = popcount(left_value^right_value);
    }else{
        left_cost_cube[x*nr_of_disp+y*nr_of_disp*width+d] =max_cost;
    }
    
    // right cost cube
    if (x+(d+min_disp)<width){
        left_value = left[x+(d+min_disp)+y*width];
        right_value = right[x+y*width];
        right_cost_cube[x*nr_of_disp+y*nr_of_disp*width+d] = popcount(left_value^right_value);
    }else{
        right_cost_cube[x*nr_of_disp+y*nr_of_disp*width+d] =max_cost;
    }



   




}