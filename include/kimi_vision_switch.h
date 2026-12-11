/* include/kimi_vision_switch.h — default of the KIMI_VISION build switch (C and C++).
 *
 * KIMI_VISION (default 1 since v1.6.0) builds image input into libkimi_fast.so: the vision tower library, the image
 * control protocol (StartupDigest switch_flags bit 30, bootstrap magic KIMICMV7) and the batch ABI's image entry
 * points. Image service still turns on only at run time, when vision.kimi lies next to the rank-0 pack and the memory
 * plan fits; otherwise the engine stays text-only and rejects images. -DKIMI_VISION=0 builds the text-only engine.
 * Every translation unit that tests KIMI_VISION includes this header, so all of them see the same value. */
#ifndef KIMI_VISION_SWITCH_H
#define KIMI_VISION_SWITCH_H

#ifndef KIMI_VISION
#define KIMI_VISION 1
#endif

#endif
