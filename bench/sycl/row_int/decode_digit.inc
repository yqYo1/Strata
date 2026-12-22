        // One full SG32 covers all 256 bins from highest to lowest.
        // The sole lane straddling the requested rank publishes the digit.
        if (item_ct1.get_sub_group().get_group_linear_id() == 0) {
            const auto sg=item_ct1.get_sub_group();
            const int top=255-8*int(sg.get_local_linear_id());
            int bins[8], total=0;
#pragma unroll
            for (int j=0;j<8;++j) {
                bins[j]=hist[0][top-j];
                total+=bins[j];
            }
            int before=above+sycl::exclusive_scan_over_group(sg,total,sycl::plus<int>());
            if (before<width && before+total>=width) {
#pragma unroll
                for (int j=0;j<8;++j) {
                    if (before+bins[j]>=width) {
                        s_digit=top-j;
                        s_above=before;
                        break;
                    }
                    before+=bins[j];
                }
            }
        }
