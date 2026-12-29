/* macOS can defer ordinary sleeps by several frames at background QoS. */
#include <pthread/qos.h>
#include <stdio.h>

#include "plat.h"
#include "runtime.h"

#define SAMPLES 11

static int check_wait(unsigned int ms)
{
	unsigned int late = 0;

	for (int i = 0; i < SAMPLES; i++) {
		uint64_t due = rt_monotonic_ns() + ms * 1000000ull;
		uint64_t woke;

		plat_game_sleep_until(due);
		woke = rt_monotonic_ns();
		if (woke < due) {
			printf("FAIL %u ms timer woke early\n", ms);
			return 1;
		}
		if (woke - due > 1000000000ull / 60)
			late++;
	}
	/* Allow isolated delays on a busy host. */
	printf("%u ms timer more than one frame late in %u of %u waits\n", ms,
	       late, SAMPLES);
	return late > SAMPLES / 2;
}

int main(void)
{
	if (pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0))
		return 1;
	return check_wait(1) || check_wait(7);
}
