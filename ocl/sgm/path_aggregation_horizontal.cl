// include inttypes.cl
// include utility.cl
// included common.cl

@DIRECTION@
@MAX_DISPARITY@
#define WARP_SIZE 32

#define feature_type uint32_t

#define PATHS_PER_WARP (WARP_SIZE / SUBGROUP_SIZE)
#define PATHS_PER_BLOCK (BLOCK_SIZE / SUBGROUP_SIZE)
// #define RIGHT_BUFFER_SIZE (MAX_DISPARITY + PATHS_PER_BLOCK)
// #define RIGHT_BUFFER_ROWS (RIGHT_BUFFER_SIZE / DP_BLOCK_SIZE)


kernel void aggregate_horizontal_path_kernel(
    global uint8_t* dest,
    global const feature_type* costs,
    int width,
    int height,
    unsigned int p1,
    unsigned int p2,
    int min_disp)
{
    if (width == 0 || height == 0) {
        return;
    }

    //buffer for shuffle 
    local feature_type shfl_buffer[BLOCK_SIZE];
    local uint32_t local_min_shared[BLOCK_SIZE];

    DynamicProgramming dp;
    init(&dp, shfl_buffer);
    const unsigned int warp_id = get_local_id(0) / WARP_SIZE;
    const unsigned int group_id = get_local_id(0) % WARP_SIZE / SUBGROUP_SIZE;
    const unsigned int lane_id = get_local_id(0) % SUBGROUP_SIZE;
    const unsigned int shfl_mask = 
        generate_mask() << (group_id * SUBGROUP_SIZE); // SUBGROUP SIZE

    const unsigned int y =
        get_group_id(0) * PATHS_PER_BLOCK +
        warp_id * PATHS_PER_WARP +
        group_id;

    const unsigned int dp_offset = lane_id * DP_BLOCK_SIZE;



    for (unsigned int iter = 0; iter < width; ++iter)
    {
        const unsigned int x = (DIRECTION > 0 ? iter : width - 1 - iter);
       
        // Compute
        if (y < height)
        {
            
            uint32_t local_costs[DP_BLOCK_SIZE];
            for (unsigned int j = 0; j < DP_BLOCK_SIZE; ++j)
            {
                local_costs[j]=costs[x*MAX_DISPARITY+y*MAX_DISPARITY*width+lane_id*DP_BLOCK_SIZE+j];
            }

            update(&dp, local_costs, p1, p2, shfl_mask, shfl_buffer, local_min_shared);
            store_uint8_vector(
                &dest[dp_offset + x * MAX_DISPARITY + y * MAX_DISPARITY * width], DP_BLOCK_SIZE,
                dp.dp);
        }
        //barrier(CLK_LOCAL_MEM_FENCE);
    }
}
