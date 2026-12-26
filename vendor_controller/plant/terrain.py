import numpy as np

class Road:
    def __init__(self,description):self.description=description;self.hazards=description['hazards']
    def height(self,x,y,known=None):
        x=np.asarray(x);y=np.asarray(y);d=self.description
        z=np.zeros(np.broadcast_shapes(x.shape,y.shape),float)
        if not d['enabled']:return z
        z+=d['hill_height']*np.exp(-.5*((x-d['hill_x'])/d['hill_sx'])**2-.5*((y-d['hill_y'])/d['hill_sy'])**2)
        z+=.12*np.sin(x/14)*np.sin(y/9)
        for h in self.hazards:
            if h['kind']=='rock' or (known is not None and h['id'] not in known):continue
            r2=((x-h['x'])**2+(y-h['y'])**2)/(h['radius']*.65)**2
            z+=h['height']*np.exp(-.5*r2)
        return z
    def gradient(self,x,y,known=None):
        # Analytic gradients; all heights are metres, slopes dimensionless.
        x=np.asarray(x);y=np.asarray(y);d=self.description
        gx=np.zeros(np.broadcast_shapes(x.shape,y.shape));gy=gx.copy()
        if not d['enabled']:return np.stack((gx,gy),axis=-1)
        h=d['hill_height']*np.exp(-.5*((x-d['hill_x'])/d['hill_sx'])**2-.5*((y-d['hill_y'])/d['hill_sy'])**2)
        gx-=h*(x-d['hill_x'])/d['hill_sx']**2;gy-=h*(y-d['hill_y'])/d['hill_sy']**2
        gx+=.12/14*np.cos(x/14)*np.sin(y/9);gy+=.12/9*np.sin(x/14)*np.cos(y/9)
        for q in self.hazards:
            if q['kind']=='rock' or (known is not None and q['id'] not in known):continue
            s=q['radius']*.65;v=q['height']*np.exp(-.5*((x-q['x'])**2+(y-q['y'])**2)/s**2)
            gx-=v*(x-q['x'])/s**2;gy-=v*(y-q['y'])/s**2
        return np.stack((gx,gy),axis=-1)
    def pose(self,state,p,known=None):
        s=np.atleast_2d(state);yaw=s[:,2];co=np.cos(yaw);si=np.sin(yaw)
        offsets=np.array([[p.wheelbase,p.track/2],[p.wheelbase,-p.track/2],[0,p.track/2],[0,-p.track/2]])
        wx=s[:,0,None]+co[:,None]*offsets[:,0]-si[:,None]*offsets[:,1]
        wy=s[:,1,None]+si[:,None]*offsets[:,0]+co[:,None]*offsets[:,1]
        wz=self.height(wx,wy,known)
        sx=(wz[:,:2].mean(axis=1)-wz[:,2:].mean(axis=1))/p.wheelbase
        sy=(wz[:,[0,2]].mean(axis=1)-wz[:,[1,3]].mean(axis=1))/p.track
        intercept=wz[:,2:].mean(axis=1)
        fit=intercept[:,None]+sx[:,None]*offsets[:,0]+sy[:,None]*offsets[:,1]
        rough=np.max(abs(wz-fit),axis=1)
        forward=np.column_stack((co,si,sx));forward/=np.linalg.norm(forward,axis=1)[:,None]
        up=np.column_stack((-sx*co+sy*si,-sx*si-sy*co,np.ones(len(s))));up/=np.linalg.norm(up,axis=1)[:,None]
        left=np.cross(up,forward);left/=np.linalg.norm(left,axis=1)[:,None]
        return dict(z=intercept,forward=forward,left=left,up=up,pitch=np.arctan(sx),roll=np.arctan(sy),roughness=rough,wheels=np.stack((wx,wy,wz),axis=-1))

    def hessian(self,x,y,known=None):
        x=np.asarray(x);y=np.asarray(y);d=self.description;shape=np.broadcast_shapes(x.shape,y.shape)
        H=np.zeros(shape+(2,2))
        if not d['enabled']:return H
        def add_gaussian(cx,cy,sx,sy,height):
            dx=x-cx;dy=y-cy;z=height*np.exp(-.5*(dx/sx)**2-.5*(dy/sy)**2)
            H[...,0,0]+=z*(dx*dx/sx**4-1/sx**2)
            H[...,1,1]+=z*(dy*dy/sy**4-1/sy**2)
            H[...,0,1]+=z*dx*dy/(sx*sx*sy*sy)
        add_gaussian(d['hill_x'],d['hill_y'],d['hill_sx'],d['hill_sy'],d['hill_height'])
        H[...,0,0]+=-.12/14**2*np.sin(x/14)*np.sin(y/9)
        H[...,1,1]+=-.12/9**2*np.sin(x/14)*np.sin(y/9)
        H[...,0,1]+=.12/(14*9)*np.cos(x/14)*np.cos(y/9)
        for h in self.hazards:
            if h['kind']=='rock' or (known is not None and h['id'] not in known):continue
            add_gaussian(h['x'],h['y'],h['radius']*.65,h['radius']*.65,h['height'])
        H[...,1,0]=H[...,0,1]
        return H
    def line_clear(self,a,b,known=None):
        frac=np.linspace(.06,.94,18);q=a[None,:]+frac[:,None]*(b-a)[None,:]
        if np.any(q[:,2]<self.height(q[:,0],q[:,1],known)+.04):return False
        for h in self.hazards:
            if h['kind']!='rock' or (known is not None and h['id'] not in known):continue
            inside=np.linalg.norm(q[:,:2]-[h['x'],h['y']],axis=1)<h['radius']
            if np.any(inside&(q[:,2]<self.height(h['x'],h['y'],known)+h['height'])):return False
        return True
    def hazard_gap(self,xy,known=None,body_radius=1.45):
        gaps=[]
        for h in self.hazards:
            if known is not None and h['id'] not in known:continue
            gaps.append(np.linalg.norm(np.asarray(xy)-[h['x'],h['y']],axis=-1)-h['radius']-body_radius)
        return np.min(gaps,axis=0) if gaps else np.full(np.asarray(xy).shape[:-1],1e6)
