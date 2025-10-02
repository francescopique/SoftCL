function position = aurora_get_pos()
        global gv
       
        aurora = gv.aurora;
        
        fprintf(aurora, 'TX 0001'); % 
        reply = fscanf(aurora);
        [~, frame] = NDIAuroraPoseOrientation_franci(reply);
        position = frame.pose;
end