#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void (*HypertraceFrameCallback)(
    void *user_data,
    const uint8_t *bgra_data,
    uint32_t width,
    uint32_t height,
    uint32_t stride
);

@interface HypertraceCaptureDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, assign) HypertraceFrameCallback callback;
@property (nonatomic, assign) void *userData;
@end

@implementation HypertraceCaptureDelegate
- (void)captureOutput:(AVCaptureOutput *)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection *)connection {
    if (!self.callback) return;

    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imageBuffer) return;

    if (CVPixelBufferLockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        return;
    }

    const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(imageBuffer);
    size_t width = CVPixelBufferGetWidth(imageBuffer);
    size_t height = CVPixelBufferGetHeight(imageBuffer);
    size_t bytesPerRow = CVPixelBufferGetBytesPerRow(imageBuffer);

    if (base && width > 0 && height > 0) {
        self.callback(
            self.userData,
            base,
            (uint32_t)width,
            (uint32_t)height,
            (uint32_t)bytesPerRow
        );
    }

    CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
}
@end

typedef struct {
    void *session;      // CFBridgingRetain(AVCaptureSession)
    void *delegate;     // CFBridgingRetain(HypertraceCaptureDelegate)
    void *queue;        // CFBridgingRetain(dispatch_queue_t)
} HypertraceCameraHandle;

static NSArray<AVCaptureDevice *> *ht_list_video_devices(void) {
    NSMutableArray<AVCaptureDeviceType> *types = [NSMutableArray arrayWithObjects:
        AVCaptureDeviceTypeBuiltInWideAngleCamera,
        nil];
    if (@available(macOS 14.0, *)) {
        [types addObject:AVCaptureDeviceTypeExternal];
        [types addObject:AVCaptureDeviceTypeContinuityCamera];
    } else {
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [types addObject:AVCaptureDeviceTypeExternalUnknown];
        #pragma clang diagnostic pop
    }
    AVCaptureDeviceDiscoverySession *discovery =
        [AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:types
                                                               mediaType:AVMediaTypeVideo
                                                                position:AVCaptureDevicePositionUnspecified];
    return discovery.devices;
}

int32_t ht_camera_device_count(void) {
    @autoreleasepool {
        return (int32_t)ht_list_video_devices().count;
    }
}

int32_t ht_camera_device_name(int32_t index, char *buf, int32_t buf_len) {
    @autoreleasepool {
        NSArray<AVCaptureDevice *> *devices = ht_list_video_devices();
        if (index < 0 || index >= (int32_t)devices.count || !buf || buf_len <= 0) {
            return -1;
        }
        const char *utf8 = devices[index].localizedName.UTF8String;
        if (!utf8) return -1;
        strncpy(buf, utf8, (size_t)(buf_len - 1));
        buf[buf_len - 1] = '\0';
        return (int32_t)strlen(buf);
    }
}

// Returns: 0 = not determined, 1 = restricted, 2 = denied, 3 = authorized
int32_t ht_camera_auth_status(void) {
    @autoreleasepool {
        AVAuthorizationStatus st = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        switch (st) {
            case AVAuthorizationStatusNotDetermined: return 0;
            case AVAuthorizationStatusRestricted: return 1;
            case AVAuthorizationStatusDenied: return 2;
            case AVAuthorizationStatusAuthorized: return 3;
            default: return 2;
        }
    }
}

// Requests permission with timeout (seconds). Returns 1 if authorized, 0 otherwise.
int32_t ht_camera_request_access(double timeout_sec) {
    @autoreleasepool {
        AVAuthorizationStatus st = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        if (st == AVAuthorizationStatusAuthorized) return 1;
        if (st == AVAuthorizationStatusDenied || st == AVAuthorizationStatusRestricted) return 0;

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block BOOL granted = NO;
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL ok) {
            granted = ok;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_time_t until = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(timeout_sec * (double)NSEC_PER_SEC));
        dispatch_semaphore_wait(sem, until);
        return granted ? 1 : 0;
    }
}

// Starts native AVFoundation capture.
// preset_mode: 0 = 640x480, 1 = 1280x720, 2 = 1920x1080
void *ht_camera_start(
    int32_t device_index,
    int32_t preset_mode,
    HypertraceFrameCallback callback,
    void *user_data,
    char *err_buf,
    int32_t err_buf_len
) {
    @autoreleasepool {
        AVAuthorizationStatus st = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        if (st == AVAuthorizationStatusDenied || st == AVAuthorizationStatusRestricted) {
            if (err_buf && err_buf_len > 0) {
                snprintf(err_buf, (size_t)err_buf_len,
                    "macOS Camera permission denied (grant camera access in System Settings > Privacy & Security > Camera)");
            }
            return NULL;
        }

        NSArray<AVCaptureDevice *> *devices = ht_list_video_devices();
        if (devices.count == 0) {
            if (err_buf && err_buf_len > 0) {
                snprintf(err_buf, (size_t)err_buf_len, "No AVFoundation video devices found");
            }
            return NULL;
        }

        int32_t idx = device_index;
        if (idx < 0 || idx >= (int32_t)devices.count) idx = 0;
        AVCaptureDevice *device = devices[idx];

        NSError *error = nil;
        AVCaptureDeviceInput *input = [AVCaptureDeviceInput deviceInputWithDevice:device error:&error];
        if (!input || error) {
            if (err_buf && err_buf_len > 0) {
                snprintf(err_buf, (size_t)err_buf_len, "Failed to open camera '%s': %s",
                    device.localizedName.UTF8String ?: "unknown",
                    error ? error.localizedDescription.UTF8String : "unknown error");
            }
            return NULL;
        }

        AVCaptureSession *session = [[AVCaptureSession alloc] init];
        [session beginConfiguration];

        AVCaptureSessionPreset preset = AVCaptureSessionPreset1280x720;
        if (preset_mode == 0) {
            preset = AVCaptureSessionPreset640x480;
        } else if (preset_mode == 2) {
            preset = AVCaptureSessionPreset1920x1080;
        }
        if ([session canSetSessionPreset:preset]) {
            session.sessionPreset = preset;
        } else if ([session canSetSessionPreset:AVCaptureSessionPreset1280x720]) {
            session.sessionPreset = AVCaptureSessionPreset1280x720;
        } else if ([session canSetSessionPreset:AVCaptureSessionPreset640x480]) {
            session.sessionPreset = AVCaptureSessionPreset640x480;
        }

        if (![session canAddInput:input]) {
            [session commitConfiguration];
            if (err_buf && err_buf_len > 0) {
                snprintf(err_buf, (size_t)err_buf_len, "Cannot add camera input to AVCaptureSession");
            }
            return NULL;
        }
        [session addInput:input];

        AVCaptureVideoDataOutput *output = [[AVCaptureVideoDataOutput alloc] init];
        output.alwaysDiscardsLateVideoFrames = YES;
        output.videoSettings = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)
        };

        HypertraceCaptureDelegate *delegate = [[HypertraceCaptureDelegate alloc] init];
        delegate.callback = callback;
        delegate.userData = user_data;

        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_queue_t queue = dispatch_queue_create("com.hypertrace.camera", attr);
        [output setSampleBufferDelegate:delegate queue:queue];

        if (![session canAddOutput:output]) {
            [session commitConfiguration];
            if (err_buf && err_buf_len > 0) {
                snprintf(err_buf, (size_t)err_buf_len, "Cannot add video output to AVCaptureSession");
            }
            return NULL;
        }
        [session addOutput:output];
        [session commitConfiguration];

        [session startRunning];

        HypertraceCameraHandle *handle = (HypertraceCameraHandle *)calloc(1, sizeof(HypertraceCameraHandle));
        handle->session = (void *)CFBridgingRetain(session);
        handle->delegate = (void *)CFBridgingRetain(delegate);
        handle->queue = (void *)CFBridgingRetain(queue);
        return (void *)handle;
    }
}

void ht_camera_stop(void *raw_handle) {
    if (!raw_handle) return;
    @autoreleasepool {
        HypertraceCameraHandle *handle = (HypertraceCameraHandle *)raw_handle;
        AVCaptureSession *session = (AVCaptureSession *)CFBridgingRelease(handle->session);
        HypertraceCaptureDelegate *delegate = (HypertraceCaptureDelegate *)CFBridgingRelease(handle->delegate);
        dispatch_queue_t queue = (dispatch_queue_t)CFBridgingRelease(handle->queue);
        delegate.callback = NULL;
        [session stopRunning];
        (void)queue;
        free(handle);
    }
}

// Hardware-accelerated native image loader (PNG, JPEG, WebP, HEIC, TIFF, GIF) -> RGBA8888
// Caller frees *out_rgba with ht_image_free().
int32_t ht_image_load_rgba(
    const char *path,
    uint8_t **out_rgba,
    uint32_t *out_width,
    uint32_t *out_height
) {
    @autoreleasepool {
        if (!path || !out_rgba || !out_width || !out_height) return -1;
        NSString *nsPath = [NSString stringWithUTF8String:path];
        NSURL *url = [NSURL fileURLWithPath:nsPath];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
        if (!src) return -2;

        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return -3;

        size_t w = CGImageGetWidth(img);
        size_t h = CGImageGetHeight(img);
        if (w == 0 || h == 0) {
            CGImageRelease(img);
            return -4;
        }

        size_t bytesPerRow = w * 4;
        uint8_t *buf = (uint8_t *)calloc(h, bytesPerRow);
        if (!buf) {
            CGImageRelease(img);
            return -5;
        }

        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGBitmapInfo bitmapInfo = kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast;
        CGContextRef ctx = CGBitmapContextCreate(buf, w, h, 8, bytesPerRow, cs, bitmapInfo);
        CGColorSpaceRelease(cs);
        if (!ctx) {
            free(buf);
            CGImageRelease(img);
            return -6;
        }

        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);

        *out_rgba = buf;
        *out_width = (uint32_t)w;
        *out_height = (uint32_t)h;
        return 0;
    }
}

void ht_image_free(uint8_t *ptr) {
    if (ptr) free(ptr);
}

// ============================================================================
// Hardware-Accelerated Native CoreGraphics Direct Vector Rasterizer (BGRA8888)
// Renders HyperTrace binary PathCmd opcodes at ANY output resolution (720p/1080p/4K)
// with zero XML parsing, zero allocations, and native BGRA byte order for VideoToolbox!
// ============================================================================

static inline float ht_read_f32(const uint8_t *p) {
    float v;
    memcpy(&v, p, sizeof(float));
    return v;
}

static inline void ht_draw_grad(
    CGContextRef ctx,
    CGGradientRef grad,
    int grad_type,
    float gx1,
    float gy1,
    float gx2,
    float gy2,
    CGGradientDrawingOptions opts
) {
    if (grad_type == 2) {
        CGPoint c = CGPointMake((CGFloat)gx1, (CGFloat)gy1);
        CGContextDrawRadialGradient(ctx, grad, c, 0.0, c, (CGFloat)gx2, opts);
    } else {
        CGContextDrawLinearGradient(ctx, grad, CGPointMake((CGFloat)gx1, (CGFloat)gy1), CGPointMake((CGFloat)gx2, (CGFloat)gy2), opts);
    }
}

static inline void ht_flush_layer(
    CGContextRef ctx,
    CGColorSpaceRef cs,
    uint32_t render_mode,
    float seam_stroke_w,
    int is_grad,
    uint8_t r,
    uint8_t g,
    uint8_t b,
    int num_stops,
    const CGFloat *grad_comps,
    const CGFloat *grad_locs,
    float gx1,
    float gy1,
    float gx2,
    float gy2,
    int has_path
) {
    if (!has_path) return;
    CGFloat rf = (CGFloat)r / 255.0;
    CGFloat gf = (CGFloat)g / 255.0;
    CGFloat bf = (CGFloat)b / 255.0;

    if (render_mode == 2) {
        // Wireframe (glowing lines on dark background)
        CGFloat wr = (CGFloat)(r < 55 ? 55 : r) / 255.0;
        CGFloat wg = (CGFloat)(g < 70 ? 70 : g) / 255.0;
        CGFloat wb = (CGFloat)(b < 95 ? 95 : b) / 255.0;
        CGContextSetRGBStrokeColor(ctx, wr, wg, wb, 1.0);
        CGContextSetLineWidth(ctx, 1.1);
        CGContextStrokePath(ctx);
        return;
    }

    if (is_grad && num_stops >= 2) {
        CGGradientRef grad = CGGradientCreateWithColorComponents(cs, grad_comps, grad_locs, (size_t)num_stops);
        CGGradientDrawingOptions opts = kCGGradientDrawsBeforeStartLocation | kCGGradientDrawsAfterEndLocation;

        if (render_mode == 1) {
            CGContextSaveGState(ctx);
            CGContextEOClip(ctx);
            ht_draw_grad(ctx, grad, is_grad, gx1, gy1, gx2, gy2, opts);
            CGContextRestoreGState(ctx);
        } else if (render_mode == 3) {
            CGPathRef path = CGContextCopyPath(ctx);
            CGContextSaveGState(ctx);
            CGContextEOClip(ctx);
            ht_draw_grad(ctx, grad, is_grad, gx1, gy1, gx2, gy2, opts);
            CGContextRestoreGState(ctx);
            if (path) {
                CGContextBeginPath(ctx);
                CGContextAddPath(ctx, path);
                CGContextSetRGBStrokeColor(ctx, 17.0 / 255.0, 19.0 / 255.0, 26.0 / 255.0, 1.0);
                CGContextSetLineWidth(ctx, 1.15);
                CGContextStrokePath(ctx);
                CGPathRelease(path);
            }
        } else {
            // FillSeamFree with matching multi-stop gradient bevel seam-seal + even-odd gradient fill
            CGPathRef path = CGContextCopyPath(ctx);
            CGContextSaveGState(ctx);
            CGContextSetLineJoin(ctx, kCGLineJoinBevel);
            CGContextSetLineWidth(ctx, (CGFloat)(seam_stroke_w > 0.1f ? seam_stroke_w : 1.1f));
            CGContextReplacePathWithStrokedPath(ctx);
            CGContextClip(ctx);
            ht_draw_grad(ctx, grad, is_grad, gx1, gy1, gx2, gy2, opts);
            CGContextRestoreGState(ctx);
            if (path) {
                CGContextSaveGState(ctx);
                CGContextBeginPath(ctx);
                CGContextAddPath(ctx, path);
                CGContextEOClip(ctx);
                ht_draw_grad(ctx, grad, is_grad, gx1, gy1, gx2, gy2, opts);
                CGContextRestoreGState(ctx);
                CGPathRelease(path);
            }
        }
        CGContextBeginPath(ctx);
        CGGradientRelease(grad);
        return;
    }

    if (render_mode == 3) {
        // Comic Cel (fill + crisp dark outline)
        CGContextSetRGBFillColor(ctx, rf, gf, bf, 1.0);
        CGContextSetRGBStrokeColor(ctx, 17.0 / 255.0, 19.0 / 255.0, 26.0 / 255.0, 1.0);
        CGContextSetLineWidth(ctx, 1.15);
        CGContextDrawPath(ctx, kCGPathEOFillStroke);
    } else if (render_mode == 1) {
        // Pure Fill (fastest)
        CGContextSetRGBFillColor(ctx, rf, gf, bf, 1.0);
        CGContextEOFillPath(ctx);
    } else {
        // FillSeamFree: adaptive bevel seam-seal + even-odd fill (zero AA/Bezier gaps without bloating thin details!)
        CGContextSetLineJoin(ctx, kCGLineJoinBevel);
        CGContextSetRGBFillColor(ctx, rf, gf, bf, 1.0);
        CGContextSetRGBStrokeColor(ctx, rf, gf, bf, 1.0);
        CGContextSetLineWidth(ctx, (CGFloat)(seam_stroke_w > 0.1f ? seam_stroke_w : 1.1f));
        CGContextDrawPath(ctx, kCGPathEOFillStroke);
    }
}

int32_t ht_rasterize_vector_bgra(
    uint32_t trace_w,
    uint32_t trace_h,
    uint32_t out_w,
    uint32_t out_h,
    uint8_t bg_r,
    uint8_t bg_g,
    uint8_t bg_b,
    uint32_t render_mode,
    float seam_stroke_w,
    const uint8_t *cmd_stream,
    size_t cmd_len,
    uint8_t *out_bgra
) {
    if (!out_bgra || out_w == 0 || out_h == 0 || trace_w == 0 || trace_h == 0) {
        return -1;
    }

    static CGColorSpaceRef s_rgb_cs = NULL;
    static dispatch_once_t s_once;
    dispatch_once(&s_once, ^{
        s_rgb_cs = CGColorSpaceCreateDeviceRGB();
    });

    CGBitmapInfo info = (CGBitmapInfo)kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
    CGContextRef ctx = CGBitmapContextCreate(
        out_bgra,
        (size_t)out_w,
        (size_t)out_h,
        8,
        (size_t)out_w * 4,
        s_rgb_cs,
        info
    );
    if (!ctx) return -2;

    CGContextSetAllowsAntialiasing(ctx, true);
    CGContextSetShouldAntialias(ctx, true);
    CGContextSetLineJoin(ctx, kCGLineJoinRound);
    CGContextSetLineCap(ctx, kCGLineCapRound);

    // Fill background
    if (render_mode == 2) {
        CGContextSetRGBFillColor(ctx, 7.0 / 255.0, 9.0 / 255.0, 15.0 / 255.0, 1.0);
    } else {
        CGContextSetRGBFillColor(
            ctx,
            (CGFloat)bg_r / 255.0,
            (CGFloat)bg_g / 255.0,
            (CGFloat)bg_b / 255.0,
            1.0
        );
    }
    CGContextFillRect(ctx, CGRectMake(0, 0, (CGFloat)out_w, (CGFloat)out_h));

    // Flip Y + scale trace coordinates cleanly to output MPEG resolution (720p/1080p/4K!)
    CGContextTranslateCTM(ctx, 0.0, (CGFloat)out_h);
    CGContextScaleCTM(ctx, (CGFloat)out_w / (CGFloat)trace_w, -((CGFloat)out_h / (CGFloat)trace_h));

    uint8_t cur_r = 0, cur_g = 0, cur_b = 0;
    CGFloat grad_comps[32];
    CGFloat grad_locs[8];
    int cur_stops = 0;
    float gx1 = 0.0f, gy1 = 0.0f, gx2 = 0.0f, gy2 = 0.0f;
    int is_grad = 0;
    int has_path = 0;
    size_t i = 0;

    while (i < cmd_len) {
        uint8_t op = cmd_stream[i++];
        switch (op) {
            case 0x10: { // BeginLayer(r, g, b)
                if (i + 3 > cmd_len) { i = cmd_len; break; }
                ht_flush_layer(ctx, s_rgb_cs, render_mode, seam_stroke_w, is_grad,
                               cur_r, cur_g, cur_b, cur_stops, grad_comps, grad_locs, gx1, gy1, gx2, gy2, has_path);
                has_path = 0;
                is_grad = 0;
                cur_r = cmd_stream[i];
                cur_g = cmd_stream[i + 1];
                cur_b = cmd_stream[i + 2];
                i += 3;
                break;
            }
            case 0x11: { // BeginGradientLayer(num_stops, x1,y1,x2,y2, stops...)
                if (i + 17 > cmd_len) { i = cmd_len; break; }
                int ns = (int)cmd_stream[i];
                if (ns < 2 || ns > 8 || i + 17 + (size_t)ns * 4 > cmd_len) { i = cmd_len; break; }
                ht_flush_layer(ctx, s_rgb_cs, render_mode, seam_stroke_w, is_grad,
                               cur_r, cur_g, cur_b, cur_stops, grad_comps, grad_locs, gx1, gy1, gx2, gy2, has_path);
                has_path = 0;
                is_grad = 1;
                cur_stops = ns;
                gx1 = ht_read_f32(cmd_stream + i + 1);
                gy1 = ht_read_f32(cmd_stream + i + 5);
                gx2 = ht_read_f32(cmd_stream + i + 9);
                gy2 = ht_read_f32(cmd_stream + i + 13);
                i += 17;
                for (int s = 0; s < ns; s++) {
                    grad_locs[s] = (CGFloat)cmd_stream[i] / 100.0;
                    grad_comps[s * 4 + 0] = (CGFloat)cmd_stream[i + 1] / 255.0;
                    grad_comps[s * 4 + 1] = (CGFloat)cmd_stream[i + 2] / 255.0;
                    grad_comps[s * 4 + 3] = 1.0;
                    grad_comps[s * 4 + 2] = (CGFloat)cmd_stream[i + 3] / 255.0;
                    if (s == 0) {
                        cur_r = cmd_stream[i + 1];
                        cur_g = cmd_stream[i + 2];
                        cur_b = cmd_stream[i + 3];
                    }
                    i += 4;
                }
                break;
            }
            case 0x12: { // BackgroundGradient(num_stops, x1,y1,x2,y2, stops...)
                if (i + 17 > cmd_len) { i = cmd_len; break; }
                int ns = (int)cmd_stream[i];
                if (ns < 2 || ns > 8 || i + 17 + (size_t)ns * 4 > cmd_len) { i = cmd_len; break; }
                CGFloat bg_comps[32];
                CGFloat bg_locs[8];
                CGPoint p0 = CGPointMake((CGFloat)ht_read_f32(cmd_stream + i + 1), (CGFloat)ht_read_f32(cmd_stream + i + 5));
                CGPoint p1 = CGPointMake((CGFloat)ht_read_f32(cmd_stream + i + 9), (CGFloat)ht_read_f32(cmd_stream + i + 13));
                i += 17;
                for (int s = 0; s < ns; s++) {
                    bg_locs[s] = (CGFloat)cmd_stream[i] / 100.0;
                    bg_comps[s * 4 + 0] = (CGFloat)cmd_stream[i + 1] / 255.0;
                    bg_comps[s * 4 + 1] = (CGFloat)cmd_stream[i + 2] / 255.0;
                    bg_comps[s * 4 + 2] = (CGFloat)cmd_stream[i + 3] / 255.0;
                    bg_comps[s * 4 + 3] = 1.0;
                    i += 4;
                }
                if (render_mode != 2) {
                    CGGradientRef bg_grad = CGGradientCreateWithColorComponents(s_rgb_cs, bg_comps, bg_locs, (size_t)ns);
                    CGContextDrawLinearGradient(ctx, bg_grad, p0, p1,
                        kCGGradientDrawsBeforeStartLocation | kCGGradientDrawsAfterEndLocation);
                    CGGradientRelease(bg_grad);
                }
                break;
            }
            case 0x13: { // BeginRadialGradientLayer(num_stops, cx, cy, r, stops...)
                if (i + 13 > cmd_len) { i = cmd_len; break; }
                int ns = (int)cmd_stream[i];
                if (ns < 2 || ns > 8 || i + 13 + (size_t)ns * 4 > cmd_len) { i = cmd_len; break; }
                ht_flush_layer(ctx, s_rgb_cs, render_mode, seam_stroke_w, is_grad,
                               cur_r, cur_g, cur_b, cur_stops, grad_comps, grad_locs, gx1, gy1, gx2, gy2, has_path);
                has_path = 0;
                is_grad = 2;
                cur_stops = ns;
                gx1 = ht_read_f32(cmd_stream + i + 1);
                gy1 = ht_read_f32(cmd_stream + i + 5);
                gx2 = ht_read_f32(cmd_stream + i + 9); // radius
                gy2 = 0.0f;
                i += 13;
                for (int s = 0; s < ns; s++) {
                    grad_locs[s] = (CGFloat)cmd_stream[i] / 100.0;
                    grad_comps[s * 4 + 0] = (CGFloat)cmd_stream[i + 1] / 255.0;
                    grad_comps[s * 4 + 1] = (CGFloat)cmd_stream[i + 2] / 255.0;
                    grad_comps[s * 4 + 2] = (CGFloat)cmd_stream[i + 3] / 255.0;
                    grad_comps[s * 4 + 3] = 1.0;
                    if (s == 0) {
                        cur_r = cmd_stream[i + 1];
                        cur_g = cmd_stream[i + 2];
                        cur_b = cmd_stream[i + 3];
                    }
                    i += 4;
                }
                break;
            }
            case 0x14: { // BackgroundRadialGradient(num_stops, cx, cy, r, stops...)
                if (i + 13 > cmd_len) { i = cmd_len; break; }
                int ns = (int)cmd_stream[i];
                if (ns < 2 || ns > 8 || i + 13 + (size_t)ns * 4 > cmd_len) { i = cmd_len; break; }
                CGFloat bg_comps[32];
                CGFloat bg_locs[8];
                CGPoint c = CGPointMake((CGFloat)ht_read_f32(cmd_stream + i + 1), (CGFloat)ht_read_f32(cmd_stream + i + 5));
                CGFloat rad = (CGFloat)ht_read_f32(cmd_stream + i + 9);
                i += 13;
                for (int s = 0; s < ns; s++) {
                    bg_locs[s] = (CGFloat)cmd_stream[i] / 100.0;
                    bg_comps[s * 4 + 0] = (CGFloat)cmd_stream[i + 1] / 255.0;
                    bg_comps[s * 4 + 1] = (CGFloat)cmd_stream[i + 2] / 255.0;
                    bg_comps[s * 4 + 2] = (CGFloat)cmd_stream[i + 3] / 255.0;
                    bg_comps[s * 4 + 3] = 1.0;
                    i += 4;
                }
                if (render_mode != 2) {
                    CGGradientRef bg_grad = CGGradientCreateWithColorComponents(s_rgb_cs, bg_comps, bg_locs, (size_t)ns);
                    CGContextDrawRadialGradient(ctx, bg_grad, c, 0.0, c, rad,
                        kCGGradientDrawsBeforeStartLocation | kCGGradientDrawsAfterEndLocation);
                    CGGradientRelease(bg_grad);
                }
                break;
            }
            case 0x01: { // MoveTo(x, y)
                if (i + 8 > cmd_len) { i = cmd_len; break; }
                float x = ht_read_f32(cmd_stream + i);
                float y = ht_read_f32(cmd_stream + i + 4);
                i += 8;
                CGContextMoveToPoint(ctx, (CGFloat)x, (CGFloat)y);
                has_path = 1;
                break;
            }
            case 0x02: { // LineTo(x, y)
                if (i + 8 > cmd_len) { i = cmd_len; break; }
                float x = ht_read_f32(cmd_stream + i);
                float y = ht_read_f32(cmd_stream + i + 4);
                i += 8;
                CGContextAddLineToPoint(ctx, (CGFloat)x, (CGFloat)y);
                break;
            }
            case 0x03: { // QuadTo(cx, cy, ex, ey)
                if (i + 16 > cmd_len) { i = cmd_len; break; }
                float cx = ht_read_f32(cmd_stream + i);
                float cy = ht_read_f32(cmd_stream + i + 4);
                float ex = ht_read_f32(cmd_stream + i + 8);
                float ey = ht_read_f32(cmd_stream + i + 12);
                i += 16;
                CGContextAddQuadCurveToPoint(ctx, (CGFloat)cx, (CGFloat)cy, (CGFloat)ex, (CGFloat)ey);
                break;
            }
            case 0x04: { // CubicTo(c1x, c1y, c2x, c2y, ex, ey)
                if (i + 24 > cmd_len) { i = cmd_len; break; }
                float c1x = ht_read_f32(cmd_stream + i);
                float c1y = ht_read_f32(cmd_stream + i + 4);
                float c2x = ht_read_f32(cmd_stream + i + 8);
                float c2y = ht_read_f32(cmd_stream + i + 12);
                float ex = ht_read_f32(cmd_stream + i + 16);
                float ey = ht_read_f32(cmd_stream + i + 20);
                i += 24;
                CGContextAddCurveToPoint(
                    ctx,
                    (CGFloat)c1x, (CGFloat)c1y,
                    (CGFloat)c2x, (CGFloat)c2y,
                    (CGFloat)ex, (CGFloat)ey
                );
                break;
            }
            case 0x05: { // Close
                CGContextClosePath(ctx);
                break;
            }
            case 0xFF: { // EndFrame
                i = cmd_len;
                break;
            }
            default:
                i = cmd_len;
                break;
        }
    }

    ht_flush_layer(ctx, s_rgb_cs, render_mode, seam_stroke_w, is_grad,
                   cur_r, cur_g, cur_b, cur_stops, grad_comps, grad_locs, gx1, gy1, gx2, gy2, has_path);
    CGContextRelease(ctx);
    return 0;
}
