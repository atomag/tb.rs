! Pinned simple-dftd3 v1.2.1 reference capture; all coordinates/cutoffs in bohr.
program periodic_reference
  use mctc_env, only: wp
  use mctc_io, only: structure_type, new
  use dftd3, only: d3_model, rational_damping_param, new_d3_model, get_dispersion, realspace_cutoff
  implicit none
  character(len=1024) :: path
  integer :: u,n,i,j,pbc(3)
  integer, allocatable :: z(:)
  real(wp), allocatable :: xyz(:,:), g(:,:)
  real(wp) :: cell(3,3), sigma(3,3), energy, cuts(3), pars(6)
  type(structure_type) :: mol
  type(d3_model) :: disp
  type(rational_damping_param) :: param
  type(realspace_cutoff) :: cutoff
  call get_command_argument(1,path)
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
  call new(mol,z,xyz,lattice=cell,periodic=(pbc/=0))
  call new_d3_model(disp,mol)
  param=rational_damping_param(s6=pars(1),s8=pars(2),s9=pars(3),a1=pars(4),a2=pars(5),alp=pars(6))
  cutoff=realspace_cutoff(cn=cuts(1),disp2=cuts(2),disp3=cuts(3))
  call get_dispersion(mol,disp,param,cutoff,energy,g,sigma)
  write(*,'(es26.17)') energy
  do i=1,n
    write(*,'(3(es26.17,1x))') g(:,i)
  end do
  do i=1,3
    write(*,'(3(es26.17,1x))') sigma(i,:)
  end do
end program periodic_reference
