/* T-30: stands in for every function of a DLL the OSL camera compiler links but never calls
   (see scripts/make_osl_stubs.py). Crashing is not an option in a helper process, so it returns null. */
extern "C" void* tlx_osl_stub() { return nullptr; }
