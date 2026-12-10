/* Read-only queries; use the installed driver's ABI, not the toolkit copy. */
#include <stdio.h>
#include <string.h>
#include "dsmi_common_interface.h"
int main(void) {
    for (unsigned int dev = 0; dev < 2; ++dev) {
        struct dsmi_hccs_lane_info lane = {0};
        unsigned int size = sizeof(lane);
        int rc = dsmi_get_device_info(dev, DSMI_MAIN_CMD_HCCS,
            DSMI_HCCS_CMD_GET_LANE_INFO, &lane, &size);
        printf("device=%u query=hccs_lane rc=%d size=%u bitmap=%u\n",dev,rc,size,lane.hccs_port_pcs_bitmap);
        struct qos_gbl_config qos = {0};
        size = sizeof(qos);
        rc = dsmi_get_device_info(dev, DSMI_MAIN_CMD_QOS,
            DSMI_QOS_SUB_GLOBAL_CONFIG, &qos, &size);
        printf("device=%u query=qos_global rc=%d size=%u enable=%u\n",dev,rc,size,qos.enable);
        struct dsmi_capability_group_info group = {0};
        rc = dsmi_get_capability_group_info(dev, DSMI_TS_AICORE, 0, &group, 1);
        printf("device=%u query=capability_group0 rc=%d state=%u sdma=%u aicore=%u aicpu=%u\n",
            dev,rc,group.state,group.sdma_number,group.aicore_number,group.aicpu_number);
    }
    return 0;
}
