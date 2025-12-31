#define uint8_t uchar
#define uint32_t uint
#define uint16_t ushort
#define SUBPIXEL_SHIFT 4
@MAX_DISPARITY@
@SUBPIXEL_ENABLE@
// #define MAX_DISPARITY 128
// #define SUBPIXEL_ENABLE 1

inline uint32_t compute_disparity_subpixel(uint16_t disp, uint16_t cost, const int left_value, const int right_value)
{
    int subp = disp;
    subp <<= SUBPIXEL_SHIFT;

    const int numer = left_value - right_value;
    const int denom = left_value - 2 * cost + right_value;
    subp += ((numer << SUBPIXEL_SHIFT) + denom) / (2 * denom);

    return subp;
}


kernel void disp_sel(
    global const uint32_t* cost_cube,
    global uint32_t* disp,
    int width,
    int height,
    int nr_of_disparities,
    int min_disp
){

    const int x = get_group_id(0)%width;
    const int y = get_group_id(0)/width;
    const int id = get_local_id(0); // id within one pixel
    local uint16_t min_buffer[32];
    local uint16_t min_idx_buffer[32];
    const int values_per_id = nr_of_disparities/32;



    uint16_t min_value = 30000; // max uint16 value as initial value
    uint16_t idx = 0;
    uint16_t actual_value = 0;


    for (int i = id*values_per_id;i<(id*values_per_id+values_per_id);i++){
        actual_value = (uint16_t)cost_cube[x*nr_of_disparities+y*width*nr_of_disparities+i];
        if (actual_value<min_value){
            min_value = actual_value;
            idx = i;
        }
    }

    min_buffer[id]=min_value;
    min_idx_buffer[id]=idx;

    barrier(CLK_LOCAL_MEM_FENCE);

    min_value = 30000;
    idx = 0;
    for (int i = 0;i<32;i++){
        if (min_buffer[i]<min_value){
            min_value = min_buffer[i];
            idx = min_idx_buffer[i];
        }
    }

    
    if (SUBPIXEL_ENABLE){
            if (idx > 0 && idx < MAX_DISPARITY - 1){
                const int left_value = (int)cost_cube[x*nr_of_disparities+y*width*nr_of_disparities+idx-1];
                const int right_value = (int)cost_cube[x*nr_of_disparities+y*width*nr_of_disparities+idx+1];
                const uint16_t res = compute_disparity_subpixel(idx,min_value,left_value,right_value);

                disp[x+y*width]=res+(min_disp<<SUBPIXEL_SHIFT);
            }else{
                disp[x+y*width]=(idx+min_disp)<<SUBPIXEL_SHIFT;
            }
    }else{
        disp[x+y*width]=(idx+min_disp)<<SUBPIXEL_SHIFT;
    }

}