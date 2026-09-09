! Timing harness for the pinned simple-dftd3 v1.2.1 library; no kernel changes.
! Usage: executable input.pbc mode iterations samples
program periodic_benchmark
  use omp_lib, only: omp_get_wtime, omp_get_num_threads
  use mctc_env, only: wp
  use mctc_io, only: structure_type, new
  use dftd3, only: d3_model, rational_damping_param, new_d3_model, get_dispersion, realspace_cutoff
  implicit none
  character(len=1024) :: path, arg, mode
  integer :: u, n, i, j, sample, iterations, samples, ios, actual_threads, pbc(3)
  integer, allocatable :: z(:)
  real(wp), allocatable :: xyz(:,:), g(:,:)
  real(wp) :: cell(3,3), sigma(3,3), energy, cuts(3), pars(6), start, init_ms, first_ms, e0
  type(structure_type) :: mol
  type(d3_model) :: disp
  type(rational_damping_param) :: param
  type(realspace_cutoff) :: cutoff
  if (command_argument_count() /= 4) error stop 'input mode iterations samples required'
  call get_command_argument(1,path)
  call get_command_argument(2,mode)
  call get_command_argument(3,arg)
  read(arg,*,iostat=ios) iterations
  if (ios /= 0) error stop 'invalid iteration count'
  call get_command_argument(4,arg)
  read(arg,*,iostat=ios) samples
  if (ios /= 0) error stop 'invalid sample count'
  if (iterations < 1 .or. iterations > 128 .or. samples < 1 .or. samples > 9) error stop 'invalid counts'
  if (trim(mode) /= 'evaluate' .and. trim(mode) /= 'init') error stop 'invalid mode'
  open(newunit=u,file=trim(path),status='old',action='read')
  read(u,*) n,pbc
  read(u,*) cuts
  read(u,*) pars
  do j=1,3
    read(u,*) cell(:,j)
  end do
  allocate(z(n),xyz(3,n),g(3,n))
  do i=1,n
    read(u,*) z(i),xyz(:,i)
  end do
  close(u)
  start=omp_get_wtime()
  call new(mol,z,xyz,lattice=cell,periodic=(pbc/=0))
  call new_d3_model(disp,mol)
  param=rational_damping_param(s6=pars(1),s8=pars(2),s9=pars(3),a1=pars(4),a2=pars(5),alp=pars(6))
  cutoff=realspace_cutoff(cn=cuts(1),disp2=cuts(2),disp3=cuts(3))
  init_ms=(omp_get_wtime()-start)*1000.0_wp
  write(*,'(a,i0)') 'ATOMS ',n
  write(*,'(a,es26.17)') 'INIT_MS ',init_ms
  if (trim(mode) == 'init') stop
  start=omp_get_wtime()
  call get_dispersion(mol,disp,param,cutoff,energy,g,sigma)
  first_ms=(omp_get_wtime()-start)*1000.0_wp
  e0=energy
  actual_threads=0
  !$omp parallel default(shared)
  !$omp single
  actual_threads=omp_get_num_threads()
  !$omp end single
  !$omp end parallel
  write(*,'(a,i0)') 'THREADS ',actual_threads
  write(*,'(a,es26.17)') 'FIRST_MS ',first_ms
  do i=1,3
    call get_dispersion(mol,disp,param,cutoff,energy,g,sigma)
  end do
  do sample=1,samples
    start=omp_get_wtime()
    do i=1,iterations
      call get_dispersion(mol,disp,param,cutoff,energy,g,sigma)
    end do
    write(*,'(a,es26.17)') 'SAMPLE_MS ',(omp_get_wtime()-start)*1000.0_wp/real(iterations,wp)
    if (abs(energy-e0)>1e-10_wp) error stop 'energy changed during repeated evaluation'
  end do
  ! Fortran gradient columns are atoms; transpose sigma for row-major reporting.
  write(*,'(a,1x,*(es26.17,1x))') 'RESULT',energy,g,transpose(sigma)
end program periodic_benchmark
