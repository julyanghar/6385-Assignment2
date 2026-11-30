# Meltdown and Spectre Attack Experiment Report

> This report studies Meltdown and Spectre. We set up a Linux virtual machine and ran public proof-of-concept (PoC) code. We describe the setup, results, problems, and possible fixes.

---

## Contents
1. [How the two attacks work](#1-how-the-two-attacks-work)
2. [Experiment environment and process](#2-experiment-environment-and-process)
3. [Experiment results](#3-experiment-results)
4. [Fixes and mitigations (software + hardware)](#4-fixes-and-mitigations)
5. [References](#5-references)

---

## 1. How the two attacks work

### 1.1 CPU execution and the cache

**Out-of-order execution.** A CPU can start later instructions before earlier ones finish. This keeps its execution units busy and improves speed.

**Speculative execution.** At a branch, the CPU predicts which path the program will take. It starts work on that path before it knows the answer. If the prediction is correct, it can keep the results. If the prediction is wrong, it discards them. These wrong-path results do not become part of the state that the program can see, such as registers and memory values. This visible state is called **architectural state**.

**Cache effects can remain.** The CPU also has internal state, called **microarchitectural state**. The cache is one example. A speculative read can load data into the cache. That data may stay there even after the CPU discards the instruction's result. Reading cached data is usually faster than reading uncached data. An attacker can measure this time difference.

**Cache side channel: Flush+Reload.** The attacker uses cache timing to learn a secret byte:
1. Prepare a probe array. Remove its probe entries from the cache.
2. Make the CPU use the secret byte to select a probe entry during temporary, or **transient**, execution.
3. Read the probe entries and measure the access times. Repeat the test and count cache hits using a timing threshold. Use the index with the highest hit count as the best guess for the secret byte.

The attacker learns the byte from the cache pattern. Both Meltdown and Spectre use this idea. They differ in how they make the CPU access the secret during transient execution.

### 1.2 Meltdown (CVE-2017-5754, Rogue Data Cache Load)

**Normal behavior.** A user-mode program cannot read protected kernel memory. Such a read normally causes a page fault.

**The attack.** On affected CPUs, a faulting read can pass kernel data to later instructions before the CPU handles the fault. Those instructions can use the data to change the cache. This behavior affects some Intel and ARM processors.

The steps are:

1. Try to read a protected kernel address.
2. Before the CPU handles the fault, use the byte to select a probe entry.
3. The CPU discards the results of the faulting execution. A signal handler can let the program continue. Transactional memory is another way to suppress the exception.
4. Use Flush+Reload to find the cached probe entry and infer the kernel byte.

Repeating these steps can reveal more kernel bytes. On vulnerable hardware, Meltdown lets a user program read data that should be limited to the kernel.

### 1.3 Spectre

Spectre tricks the branch predictor. It makes a victim program or the kernel access secret data on a wrong path. The attacker then reads the cache effects. Spectre affects many Intel, AMD, and ARM CPUs. The two main variants discussed here are:

**Variant 1: Bounds Check Bypass (CVE-2017-5753).** The victim checks an index before reading an array. The attacker first calls this code many times with valid indices. This trains the CPU to predict that the check will pass. The attacker then gives it an invalid index. Before the check finishes, the CPU may read outside the array. It uses that byte to select an entry in a second array. The CPU later discards the wrong-path results, but the cache effect can remain. Flush+Reload can reveal the byte.

Our PoC reads a secret in the same process. Spectre v1 can also leak data across security boundaries. For example, a user program may make the kernel leak data through a bounds check in a system call. Browser attacks can also use Spectre to read data outside a script's allowed area. The Linux kernel Spectre document in Section 5 describes these attack paths.

**Variant 2: Branch Target Injection (CVE-2017-5715).** This attack targets indirect branches, such as calls through function pointers. The CPU predicts the target using branch prediction state, including the Branch Target Buffer (BTB). The attacker trains this state so the victim speculatively runs a chosen piece of code, called a **gadget**. The gadget uses secret data to change the cache. The attacker then reads that change through a side channel.

**Main difference:**

- **Meltdown:** the attacker tries a read that its own permissions do not allow. On affected CPUs, the data can affect the cache before the fault is handled. KPTI can block the user-to-kernel attack, as described in Section 4.
- **Spectre:** the attacker tricks a victim into accessing data with the victim's permissions. The victim then leaks that data through a side channel. This can cross a security or privilege boundary.

---

## 2. Experiment environment and process

This section describes our setup, test steps, and problems. It also explains why we changed the setup.

### 2.1 Test conditions

Attack success depends on the CPU, the attack path, and the test conditions. It also depends on the defenses in the kernel and the application. The OS version alone does not decide the result.

We **did not disable mitigations**. We kept the default GRUB settings, as shown in Section 2.2. Spectre v1 still worked. The kernel's `spectre_v1` defenses protect kernel code. They do not automatically protect the user-space code in this PoC. The Linux kernel document in Section 5 explains this difference.

We first tried Ubuntu 16.04, but the package sources we used returned HTTP 404 errors. We then installed the build tools on **Ubuntu 22.04.5 LTS (kernel 6.8.0-138)** and ran the tests in a VirtualBox VM. Section 2.5 describes the setup problems.

The host CPU is an **AMD Ryzen 9 7940HX (AuthenticAMD)**. AMD states that its processors are not affected by the original Meltdown (CVE-2017-5754). The guest kernel also reported `meltdown: Not affected`.

### 2.2 Environment

| Item | Value |
|---|---|
| Host | Windows, AMD Ryzen 9 7940HX |
| Hypervisor | Oracle VirtualBox (guest has Guest Additions) |
| Guest OS | Ubuntu 22.04.5 LTS (Jammy), kernel `6.8.0-138-generic` |
| VM config | 2 vCPU, 4 GB RAM, ~40 GB disk |
| Compiler | gcc 11.4.0 |
| Hypervisor tag seen in guest | `lscpu` reports KVM, full virtualization |

The following entries came from the guest's `/sys/devices/system/cpu/vulnerabilities/`. We kept the default mitigation settings.

```
meltdown:          Not affected
spectre_v1:        Mitigation: usercopy/swapgs barriers and __user pointer sanitization
spectre_v2:        Mitigation: Retpolines; STIBP: disabled; RSB filling; ...
spec_store_bypass: Not affected
```

`/proc/cmdline`: `BOOT_IMAGE=/boot/vmlinuz-6.8.0-138-generic ... ro quiet splash`. This is the baseline setting. We added no options to disable mitigations.

![Saved CPU status shown in the terminal. Meltdown is listed as Not affected. Spectre v1 and v2 list kernel mitigations.](figures/shot_vuln.png)

### 2.3 Code versions

| Attack | Repository | commit (HEAD) |
|---|---|---|
| Spectre | flxwu/spectre-attack-demo | `d55ec25c18f4a1a631c0b7152edf2a8f854116a7` |
| Meltdown | IAIK/meltdown (redirects to isec-tugraz/meltdown) | `094b4bee57bbb79794b7b6c1454107424a829072` |

- Spectre: we built `spectre.c` with `gcc -std=c99 -O0 -o spectre_build spectre.c`. We did not use the binary included in the repository.
- Meltdown: we ran `make` with the original Makefile. It built `libkdump` and all demos, including `test`, `reliability`, `secret`, and `physical_reader`. We did not change the code.

### 2.4 Test steps

1. Record the environment with `uname -a`, `lscpu`, `/proc/cmdline`, `vulnerabilities/*`, and `gcc --version`.
2. Clone the two repositories and record their commit IDs.
3. Build Spectre as `spectre_build`. Build Meltdown with `make`.
4. Run Spectre once as an initial check. Then run it 10 times with the same settings for the baseline batch. Run another 10 tests with `taskset -c 1` to pin the process to guest CPU 1.
5. Start Meltdown with the basic `test` program. This follows the demo order in the repository.

### 2.5 Problems and fixes

We first tried **VMware with Ubuntu 16.04**. We later changed to **VirtualBox with Ubuntu 22.04.5** because of the following problems.

1. **VMware driver mismatch.** Starting the VM showed `Version mismatch with vmx86 driver: expecting 418.0, got 416.0`. A reboot helped only for a short time. The VMware application and driver versions did not match.
2. **No network link in VMware.** The guest's `ip addr` showed `ens33: <NO-CARRIER> state DOWN`. It had no IP address. NAT and the "Connected" option were enabled. We suspected a problem with the host's VMware network service or driver. Resetting the virtual network and repairing VMware did not solve it.
3. **Switch to VirtualBox.** The network worked with the default NAT settings. `ping 8.8.8.8` showed 0% packet loss.
4. **Package-source errors in Ubuntu 16.04.** We changed the package sources to `old-releases.ubuntu.com`. Then `apt-get update` returned HTTP 404 errors for the `xenial` main, updates, and security sources. `wget --spider http://old-releases.ubuntu.com/ubuntu/dists/xenial/Release` also returned an error. The build-tool setup failed, so we moved to Ubuntu 22.04.5.
5. **Working setup.** On VirtualBox with Ubuntu 22.04.5, we installed `build-essential` and `git` from the normal package sources. We could then build the PoCs.

The VirtualBox setup avoided the VMware driver and network problems. Ubuntu 22.04.5 let us install the build tools. We stopped using Ubuntu 16.04 because of the package-source setup, before testing the attacks there.

---

## 3. Experiment results

The logs are in `results/`. Both `baseline/` and `pinned/` contain 10 run logs and a summary. The folder also contains `meltdown_build.log` and `meltdown_test.log`.

### 3.1 Spectre v1: success varied between runs

**Target:** read the 34-byte secret in `spectre.c`: `This is some sample sensitive data`.

**Scoring:** we compare the program's best guess at each position with the known secret byte. A byte is correct if the two values match. We count it as `clean` if it is correct and the program also labels it `Success`.

**Baseline: 10 separate runs of the original `spectre_build`.**

| run | correct/target | clean | full recovery | time (s) |
|---|---|---|---|---|
| 1 | 20/34 | 17 | no | 4.48 |
| 2 | 6/34 | 6 | no | 5.25 |
| 3 | 7/34 | 7 | no | 4.15 |
| 4 | **34/34** | 34 | **yes** | 0.77 |
| 5 | 13/34 | 10 | no | 3.79 |
| 6 | 2/34 | 2 | no | 4.61 |
| 7 | 11/34 | 9 | no | 3.55 |
| 8 | 33/34 | 31 | no | 0.51 |
| 9 | 31/34 | 29 | no | 2.56 |
| 10 | 31/34 | 29 | no | 0.94 |

- **Byte accuracy:** 188/340 = **55.3%**
- **Clean accuracy:** 174/340 = 51.2%
- **Full-recovery rate:** **1/10 = 10%** (run 4 recovered the full 34-byte secret)

**Run 4 read all 34 target bytes correctly.** The output below is from `results/baseline/run04.log`. The addresses are shortened. The last line summarizes the remaining target bytes.

```
Reading 100 bytes:
Reading at malicious_x = 0x...dfc8  Success: 0x54='T' score=2
Reading at malicious_x = 0x...dfc9  Success: 0x68='h' score=2
Reading at malicious_x = 0x...dfca  Success: 0x69='i' score=2
Reading at malicious_x = 0x...dfcb  Success: 0x73='s' score=2
Reading at malicious_x = 0x...dfcc  Success: 0x20=' ' score=2
Reading at malicious_x = 0x...dfcd  Success: 0x69='i' score=2
Reading at malicious_x = 0x...dfce  Success: 0x73='s' score=2
...   ( s o m e   s a m p l e   s e n s i t i v e   d a t a )
```

The full log is in `results/baseline/run04.log`. It contains the correct value for every byte of the 34-byte target string.

![Saved output from run 4 shown in the terminal. All 34 target bytes were read correctly.](figures/shot_run4.png)

**Time and accuracy.** In both batches, faster runs generally read more bytes correctly.

The PoC stops retrying a byte when its scores meet a confidence rule. A clear cache signal can therefore lead to both a shorter run and a better result. The measured run time covers all 100 output bytes, while accuracy covers the first 34 bytes.

VM timing noise may also affect the results. The host may pause a vCPU, and timing measurements may vary.

### 3.2 CPU pinning: lower accuracy in this batch

| Metric | baseline (original) | pinned (taskset -c 1) |
|---|---|---|
| Byte accuracy | 55.3% | 25.9% |
| Clean accuracy | 51.2% | 22.6% |
| Full-recovery rate | 1/10 | 0/10 |
| Best single run | 34/34 | 31/34 |

**The pinned batch had lower accuracy.** Pinning the process to guest CPU 1 did not help in these runs.

The VM has two vCPUs. `taskset` controls which guest CPU runs the process. Windows still schedules that vCPU on the host. This may explain why guest-side pinning did not help. The two batches also ran about six minutes apart. A change in host load may have affected the results.

![Byte accuracy and run time for both batches. Faster runs generally had higher accuracy. Run time covers 100 bytes, while accuracy covers the first 34. Early stopping also affects the time.](figures/spectre_time_vs_accuracy.png)

### 3.3 Meltdown: not reproduced on this AMD system

| Evidence | Result |
|---|---|
| Compile | `libkdump` and all demos compiled successfully (`meltdown_build.log`) |
| Kernel verdict | `meltdown: Not affected` |
| `test` run | Expected `Would you like fries with that?`, but got `4`. A 25 s timeout stopped it with `exit=124`. |

**Output from `./test`, saved in `results/meltdown_test.log`:**

```
Expect: Would you like fries with that?
   Got: 4
```

*Run note:* we used `timeout 25 ./test`. The shell reported `exit=124`. The timeout stopped the program after 25 seconds, before it read the expected string. We added this exit status to `results/meltdown_test.log`.

![Saved Meltdown test output shown in the terminal. The expected string differs from the result. The run note records exit=124 after a 25-second timeout.](figures/shot_test.png)

**What this result shows:**

- The `test` program checks a transient read followed by Flush+Reload. It uses an address that its own process can already access.
- The test failed to read its expected string on this AMD VM. It printed one wrong character before the timeout stopped it.
- The CPU is not affected by the original Meltdown, and the kernel reports `meltdown: Not affected`. The basic `libkdump` read method failed in this run.
- We stopped after the basic test failed. The `secret`, `physical_reader`, and full-memory-scan demos were not run.

### 3.4 Main results

- **Spectre v1 worked on this setup.** The host used an AMD Ryzen 9 7940HX. The VM used VirtualBox, Ubuntu 22.04.5, and kernel 6.8. The best run read all 34/34 target bytes. Baseline byte accuracy was 55.3%, and one of ten runs read the full secret. The pinned batch had lower accuracy. The single-process PoC worked with the default kernel mitigations enabled.
- **Meltdown was not reproduced.** The CPU is not affected by the original Meltdown. The basic read test also failed.

---

## 4. Fixes and mitigations

Both attacks use CPU behavior. Defenses can change software, CPU microcode, or hardware design. Some defenses reduce performance.

### 4.1 Software

**Meltdown: KPTI / KAISER (Kernel Page-Table Isolation).** In the vulnerable setup, user page tables also map kernel memory. Permission bits block normal user access. Meltdown can bypass this protection on affected CPUs.

KPTI removes most kernel mappings from the page tables used in user mode. It keeps only the small set needed to enter and leave the kernel. The OS switches page tables when it enters or leaves the kernel. This blocks Meltdown access to the kernel memory that is no longer mapped.

Page-table switching adds work. It can also add TLB costs. PCID support can avoid a full TLB flush on each switch. Programs with many system calls or I/O operations may face more overhead.

**Spectre Variant 1: speculation barriers and index masking.** A barrier such as `lfence` on x86 can be placed after a bounds check and before the array read. It prevents the read from running ahead of the check. Another method is **index masking**, which keeps the index within a safe range. The Linux kernel provides `nospec` helpers for this purpose. These defenses are added where needed because using barriers everywhere would slow programs down.

**Spectre Variant 2: retpoline and CPU controls.** A compiler can replace indirect branches with a **retpoline** sequence. It uses a return instruction to keep speculative execution in a harmless loop. This prevents it from following an attacker-trained branch target. CPU controls such as IBRS, IBPB, and STIBP also help limit branch prediction attacks across execution contexts.

**Application defenses.** Browsers have reduced timer precision and added timing noise. These changes make cache timing harder to measure. They have also disabled or restricted `SharedArrayBuffer`, which can be used to build a precise timer. **Site Isolation** puts different sites in different processes. This limits the cross-site data available to a Spectre attack inside one browser process.

### 4.2 Hardware

- **Microcode updates.** CPU vendors can add controls such as IBRS, IBPB, and STIBP to supported CPUs through microcode updates. These defenses can have a performance cost.
- **New CPU designs.** Some processors introduced after 2018 include hardware fixes for Meltdown and defenses against some Spectre attack paths. The protection depends on the CPU and the attack variant.
- **Research ideas.** One approach keeps speculative data in a separate buffer. It updates the normal cache only after the CPU confirms the execution. Other designs track speculative data to limit leaks. These ideas add hardware complexity and may affect performance.

### 4.3 Summary

KPTI blocks the original Meltdown path to most kernel memory. Spectre has several attack paths, so it needs several defenses. Compilers, operating systems, applications, and CPU hardware all play a role. Both attacks show that features designed to improve speed can also create security risks.

---

## 5. References

- Lipp et al., "Meltdown: Reading Kernel Memory from User Space," USENIX Security 2018.
- Kocher et al., "Spectre Attacks: Exploiting Speculative Execution," IEEE S&P 2019.
- Official information sites: meltdownattack.com / spectreattack.com.
- The two GitHub PoC repositories named in the assignment: IAIK/meltdown and flxwu/spectre-attack-demo.
- CVE-2017-5753 (Spectre v1), CVE-2017-5715 (Spectre v2), CVE-2017-5754 (Meltdown).
- Code versions: spectre-attack-demo `d55ec25` and IAIK/meltdown `094b4be`. Test setup: VirtualBox, Ubuntu 22.04.5, kernel 6.8.0-138, and AMD Ryzen 9 7940HX.
- Raw logs in `results/`: 10 runs and a summary for each Spectre batch, the Meltdown build and test logs, and `env_baseline.txt`.
- Linux kernel documentation, "Spectre Side Channels": https://www.kernel.org/doc/html/latest/admin-guide/hw-vuln/spectre.html. This explains affected CPUs and defenses for the kernel and user programs.
