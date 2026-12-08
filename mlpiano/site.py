"""Measure the current five-key patch and RGB-to-depth offset on a hands-free frame."""
import cv2
import numpy as np


def _ordered_box(contour):
    corners = cv2.boxPoints(cv2.minAreaRect(contour))
    by_y = corners[np.argsort(corners[:, 1])]
    front = by_y[:2][np.argsort(by_y[:2, 0])]
    back = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.float32([front[0],front[1],back[1],back[0]])


def _candidate_images(gray):
    # In the fixed mounting orientation the plain white fronts face the image top.
    top = np.percentile(gray,98)
    for ratio in (.94,.88,.80,.72):
        binary = np.uint8(gray > ratio*top)
        binary = cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
        contours, _ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:3]:
            if cv2.contourArea(contour) < 5000:
                continue
            box = _ordered_box(contour)
            w = int(round(np.linalg.norm(box[1]-box[0])))
            h = int(round(np.linalg.norm(box[3]-box[0])))
            if not (200 < w <= 660 and 35 < h < w/2 and abs(box[1,1]-box[0,1]) < .28*w):
                continue
            target = np.float32([[0,0],[w,0],[w,h],[0,h]])
            transform = cv2.getPerspectiveTransform(box,target)
            inverse = np.linalg.inv(transform)
            # A shadow can end a bright connected contour in the middle of
            # the keyboard. Keep its measured orientation, but check both
            # sides of the intended central five keys in the original RGB-D.
            # The center band avoids peripheral stands and room backgrounds.
            center_pixel = np.float32([[(gray.shape[1]-1)/2, box[:,1].mean()]])
            center_x = _map(center_pixel,transform)[0,0]
            if center_x-h < 0 or center_x+h > w:
                band_w = int(.8 * gray.shape[1])
                shift = np.eye(3)
                shift[0,2] = center_x-band_w/2
                wide_inverse = inverse @ shift
                wide = cv2.warpPerspective(gray,np.linalg.inv(wide_inverse),(band_w,h))
                yield wide, wide_inverse
            yield cv2.warpPerspective(gray,transform,(w,h)), inverse


def _grid(rect):
    h,w = rect.shape
    front = np.median(rect[int(.18*h):int(.35*h)],axis=0).astype(np.float32)
    back = np.median(rect[int(.54*h):int(.84*h)],axis=0)
    if np.median(front) < 70:
        return None
    # White-key seams can be only a pixel wide. Use their local contrast.
    padded = np.pad(front,6,mode="edge")
    neighbors = np.lib.stride_tricks.sliding_window_view(padded,13)
    shoulders = np.minimum(np.median(neighbors[:,:4],axis=1),np.median(neighbors[:,9:],axis=1))
    seam = shoulders - front
    low,high = np.percentile(back,[12,85])
    dark = np.float32(back < low+.40*(high-low))
    dark = np.convolve(dark,np.ones(5)/5,mode="same")
    period = (1,1,0,1,1,1,0)  # after C, D, E, F, G, A, B
    steps = np.arange(-7,9)
    expected = np.array([period[(k-1)%7] for k in steps])
    best = None
    for pitch in np.arange(max(10.,.12*h),min(48.,.27*h),.25):
        edge = np.arange(int(np.ceil(5*pitch)),w-2)
        if len(edge)==0:
            continue
        boundaries = np.rint(edge[:,None]-np.arange(6)*pitch).astype(int)
        candidates = np.clip(boundaries[:,:,None]+[-2,-1,0,1,2],0,w-1)
        best_seams = np.take_along_axis(candidates,
                    np.argmax(seam[candidates],axis=2)[:,:,None],axis=2)[:,:,0]
        contrasts = seam[best_seams]
        sample = np.rint(edge[:,None]-steps*pitch).astype(int)
        visible = (sample >= 5) & (sample < w-5)
        agree = (dark[np.clip(sample,0,w-1)] > .4) == expected
        match = (visible&agree).sum(1) / np.maximum(visible.sum(1),1)
        # All four interior black/white transitions and most surrounding black
        # groups must agree. A missing outer edge is allowed.
        allowed = ((contrasts>8).sum(1)>=5) & (match>=.89) & (visible.sum(1)>=7)
        allowed &= np.all(agree[:,(steps>=1)&(steps<=4)],axis=1)
        if not allowed.any():
            continue
        residual = np.abs(best_seams-boundaries).mean(1)
        score = match*10 + np.minimum(contrasts,45).mean(1)/15 - .28*residual
        score -= np.abs(edge-2.5*pitch-w*.5)/w
        i = int(np.argmax(np.where(allowed,score,-np.inf)))
        if best is None or score[i]>best[0]:
            predicted = edge[i]-np.arange(6)*pitch
            refined = np.where(contrasts[i]>8,best_seams[i],predicted)
            best = (float(score[i]),refined,pitch,float(match[i]),(contrasts[i]>8).tolist())
    return best


def _map(points, transform):
    return cv2.perspectiveTransform(np.float32(points)[None],transform)[0]


def _score(x, y):
    x,y = x-x.mean(),y-y.mean()
    return float((x@y) / max(1.e-8,np.linalg.norm(x)*np.linalg.norm(y)))


def _fit_edge(gray, inverse, seams, h, pitch, front):
    """Fit a line to the visible key-to-table or key-to-case transition.

    The bright contour is only a search window, its bounding rectangle can
    change length with exposure or reflections even on a stationary key.
    """
    right,left=seams[0],seams[-1]
    y0,y1=(-.32*h,.21*h) if front else (.72*h,1.38*h)
    rows=np.arange(int(np.floor(y0))-6,int(np.ceil(y1))+7)
    # Use multiple physical strips. Whites are still brighter than the case
    # at the rear but can be narrow between black keys; use the 78th centile.
    samples=[]
    for x in (seams[:-1]+seams[1:])*.5:
        cols=np.arange(round(x-.48*pitch),round(x+.48*pitch)+1)
        xx,yy=np.meshgrid(cols,rows)
        points=_map(np.column_stack((xx.ravel(),yy.ravel())),inverse).reshape(*xx.shape,2)
        raw=cv2.remap(gray,points[...,0].copy(),points[...,1].copy(),cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        profile=np.percentile(raw,78,axis=1)
        windows=np.lib.stride_tricks.sliding_window_view(profile,11)
        # The long step enforces sustained contrast. The short step centers
        # the result on the actual edge rather than on a distant highlight.
        sustained=np.median(windows[:,7:],axis=1)-np.median(windows[:,:4],axis=1)
        local=windows[:,6]-windows[:,4]
        sign=1 if front else -1
        score=.50*sign*sustained+.50*sign*local
        best=int(np.argmax(score))
        if sign*sustained[best]>=9 and score[best]>=9:
            samples.append([float(x),float(rows[best+5]),float(score[best])])
    if len(samples)<3:
        raise ValueError("Insufficient contrast at the observed white-key boundary")
    pts=np.asarray(samples)
    selected=None
    for i in range(len(pts)):
        for j in range(i):
            slope=(pts[i,1]-pts[j,1])/(pts[i,0]-pts[j,0])
            if abs(slope)>.16:
                continue
            line=pts[j,1]+slope*(pts[:,0]-pts[j,0])
            residual=np.abs(line-pts[:,1])
            good=residual<=max(1.7,.085*pitch)
            rank=(int(good.sum()),-float(residual[good].mean()))
            if selected is None or rank>selected[0]:
                selected=(rank,good)
    if selected is None or selected[0][0]<3:
        raise ValueError("Observed key boundary is inconsistent across the five white keys")
    good=selected[1]
    slope,offset=np.polyfit(pts[good,0],pts[good,1],1)
    ends=np.float32([[right,right*slope+offset],[left,left*slope+offset]])
    info=dict(strips_rgb=_map(pts[:,:2],inverse).tolist(),supported=good.tolist(),
              fit_max_error_px=float(np.abs(pts[good,1]-(pts[good,0]*slope+offset)).max()))
    return _map(ends,inverse),info


def _register(rect, inverse, depth):
    h,w = rect.shape
    yy,xx = np.mgrid[:h,:w]
    points = _map(np.stack([xx,yy],axis=-1).reshape(-1,2),inverse).reshape(h,w,2)
    px,py = np.rint(points).astype(int).transpose(2,0,1)
    # Use widely separated stripes and held-out rows. Follow the keyboard's
    # actual orientation but evaluate displacements in native image pixels.
    windows = np.linspace(.16*w,.84*w,5,dtype=int)
    offsets = np.arange(-32,33)
    radius = max(25,int(.13*w))
    def xxmatch(yrange):
        fits = []
        for center in windows:
            sl = np.s_[int(h*yrange[0]):int(h*yrange[1]),max(0,center-radius):min(w,center+radius)]
            x,y = px[sl],py[sl]
            signal = (1.-rect[sl].mean(axis=0)/255)
            scores = []
            for off in offsets:
                z = depth[np.clip(y,0,depth.shape[0]-1),np.clip(x+off,0,depth.shape[1]-1)]
                scores.append(_score(signal,(z==0).mean(axis=0)))
            index = int(np.argmax(scores))
            offset = int(offsets[index])
            competition = np.array(scores)[np.abs(offsets-offset)>5]
            fits.append((float(x.mean()),offset,scores[index],float(scores[index]-competition.max())))
        return np.array(fits)
    train = xxmatch((.48,.65))
    check = xxmatch((.71,.83))
    usable = (train[:,2]>.45)&(train[:,3]>.09)&(np.abs(train[:,1])<31)
    verified = (check[:,2]>.45)&(check[:,3]>.09)&(np.abs(check[:,1])<31)
    if usable.sum()<3 or verified.sum()<3:
        raise ValueError("Depth registration could not distinguish the black-key pattern")
    slope,intercept = np.polyfit(train[usable,0],train[usable,1],1)
    ex = check[verified,1]-(check[verified,0]*slope+intercept)
    if np.max(np.abs(ex))>3.5 or abs(slope)>.12:
        raise ValueError("Held-out depth rows disagree with horizontal registration")

    yfits=[]
    for center in windows:
        col = slice(max(0,center-radius//2),min(w,center+radius//2))
        gray = rect[:,col]
        columns = np.median(gray[int(h*.54):int(.75*h)],axis=0)<.62*np.median(gray[int(h*.13):int(.32*h)])
        if columns.sum()<5:
            continue
        rgb = 1-gray[:,columns].mean(1)/255.
        x,y = px[:,col][:,columns],py[:,col][:,columns]
        x = np.clip(np.rint((1+slope)*x+intercept).astype(int),0,depth.shape[1]-1)
        rows = np.arange(int(.23*h),int(.63*h))
        offsets_y = np.arange(-16,17)
        scores=[]
        for off in offsets_y:
            z=depth[np.clip(y[rows]+off,0,depth.shape[0]-1),x[rows]]
            scores.append(_score(rgb[rows],(z==0).mean(1)))
        best=int(np.argmax(scores))
        if scores[best]>.72 and abs(offsets_y[best])<16:
            yfits.append((float(x.mean()),int(offsets_y[best]),float(scores[best])))
    if len(yfits)<4:
        raise ValueError("Black-key tips do not provide sufficient vertical depth registration")
    dy=float(np.median([a[1] for a in yfits[::2]]))
    ey=np.array([a[1]-dy for a in yfits[1::2]])
    if np.max(np.abs(ey))>4:
        raise ValueError("Held-out black-key tips disagree with vertical registration")
    return dict(image_size=[depth.shape[1],depth.shape[0]],passed=True,slope=float(slope),
                intercept_px=float(intercept),dy_px=dy,
                horizontal_fit=train.tolist(),horizontal_check=check.tolist(),vertical_stripes=yfits,
                heldout_x_max_px=float(np.max(np.abs(ex))),heldout_y_max_px=float(np.max(np.abs(ey))),
                scope="Registration of key-top patterns in one static frame, no 3D hand calibration.")


def calibrate_layout(empty_bgr, depth_mm):
    """Fresh, hands-off and lit, image-top-facing keys. Returns JSON-safe calibration."""
    if empty_bgr.shape!=(480,640,3) or depth_mm.shape!=(480,640) or depth_mm.dtype!=np.uint16:
        raise ValueError("Use 640 x 480 BGR and driver-registered uint16 mm depth")
    gray = cv2.cvtColor(empty_bgr,cv2.COLOR_BGR2GRAY)
    last_error = None
    for rect, inverse in _candidate_images(gray):
        match = _grid(rect)
        if match is None:
            continue
        _, seams, pitch, agreement, seam_measured = match
        h,_ = rect.shape
        # On this overhead KOMPLETE rig, contours containing just the bright
        # front half are too short to support a middle/rear surface sample.
        if not 4.9 <= h/pitch <= 7.2:
            continue
        index=np.arange(6)
        measured=np.array(seam_measured)
        step,origin=np.polyfit(index[measured],seams[measured],1)
        seams=np.where(measured,seams,origin+step*index)
        try:
            front,ff=_fit_edge(gray,inverse,seams,h,pitch,True)
            back,bf=_fit_edge(gray,inverse,seams,h,pitch,False)
            if not np.all((4.9*pitch<np.linalg.norm(back-front,axis=1)) &
                          (np.linalg.norm(back-front,axis=1)<7.2*pitch)):
                raise ValueError("Measured front-to-back length disagrees with white-key spacing")
            registration = _register(rect,inverse,depth_mm)
        except ValueError as error:
            last_error=error
            continue
        corners=np.array([front[0],front[1],back[1],back[0]])
        right,left = seams[0],seams[-1]
        return dict(version=2,method="observed_white_seams_groups_and_end_edges",anchor_lane=1,
                    anchor_pitch_class="C",anchor_absolute_verified=False,
                    corners=corners.tolist(),visible_white_key_count=5,white_front_fraction=.29,
                    observed_boundary_fits=dict(front=ff,back=bf),
                    white_seam_positions_rectified=seams.tolist(),white_pitch_rectified_px=float(pitch),
                    normalized_seams=((seams-right)/(left-right)*5).tolist(),
                    measured_seams=seam_measured,black_pattern_agreement=agreement,
                    registration=registration)
    if last_error is not None:
        raise last_error
    raise ValueError("Cannot locate five white fronts and a repeating black-key group. Clear and light the keyboard.")
